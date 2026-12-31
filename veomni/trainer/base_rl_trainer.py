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

import math
from dataclasses import asdict, replace
from typing import Any, Dict, List

import torch
import torch.nn as nn
from transformers.modeling_outputs import ModelOutput

from ..data.data_collator import MainCollator as Preforward
from ..data.data_collator import PostCollator as Postforward
from ..data.data_collator import _get_tail_padding_length
from ..data.dataset import get_length_fn
from ..distributed.parallel_state import get_parallel_state, use_parallel_state
from ..distributed.sequence_parallel import gather_outputs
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
        train = self.args.train
        pad_to_length = train.pad_to_length
        if pad_to_length and train.dyn_bsz_count_mode == "effective":
            # Match the dataloader's physical cap even when the supervised token budget is smaller.
            pad_to_length = math.ceil(pad_to_length * train.dyn_bsz_physical_overflow_ratio)
        self.pre_forward = Preforward(pad_to_length=pad_to_length)
        self.post_forward = Postforward()

    # rewrite: do not build collate_fn in dataloader, as we pack and sp slice data in training loop in preforward
    def _build_dataloader(self):
        """Do not build collate_fn for RL trainer."""
        args: VeOmniArguments = self.args
        dataloader_kwargs = asdict(args.data.dataloader)
        dataloader_type = dataloader_kwargs.pop("type")
        dataloader_kwargs.pop("use_background_prefetcher", None)
        warmup_tokens = args.train.bsz_warmup_init_mbtoken
        if args.train.pad_to_length and args.train.dyn_bsz_count_mode == "total":
            # Unlike effective-token batching, total-token batching has no separate physical cap.
            warmup_tokens = min(warmup_tokens, args.train.pad_to_length)
        self.train_dataloader = build_dataloader(
            dataloader_type=dataloader_type,
            dataset=self.train_dataset,
            micro_batch_size=args.train.micro_batch_size,
            global_batch_size=args.train.global_batch_size,
            dataloader_batch_size=args.train.dataloader_batch_size,
            max_seq_len=args.data.max_seq_len,
            train_steps=args.train_steps,
            bsz_warmup_ratio=args.train.bsz_warmup_ratio,
            bsz_warmup_init_mbtoken=warmup_tokens,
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
        collator = self.pre_forward
        # A forced singleton or masked positions excluded from the loader's count
        # can make a valid pack longer than the target. Keep the whole pack for this step.
        if (
            collator.pad_to_length
            and sum(sample["input_ids"].size(-1) for sample in micro_batch) > collator.pad_to_length
            and (len(micro_batch) == 1 or get_length_fn(micro_batch) <= collator.pad_to_length)
        ):
            collator = replace(collator, pad_to_length=False)
        return super().preforward(collator(micro_batch))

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
            tail_padding_length = _get_tail_padding_length(micro_batch)
            if tail_padding_length > 0:
                labels = labels[..., :-tail_padding_length]
            labels = nn.functional.pad(labels, (0, 1), value=-100)
            labels = labels[..., 1:].contiguous()

        logits = logits.float()
        shift_labels = labels.view(-1)

        loss = nn.functional.cross_entropy(logits, shift_labels, ignore_index=-100, reduction="mean")

        outputs.loss = loss
        outputs.logits = logits  # logits_list
        return super().postforward(outputs, micro_batch)
