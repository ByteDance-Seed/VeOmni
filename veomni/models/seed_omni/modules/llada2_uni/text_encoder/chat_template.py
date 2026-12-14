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

"""LLaDA2.0-Uni (GlmImage) chat template and dLLM masking helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from veomni.utils.constants import IGNORE_INDEX

from ....utils.conversation import ConversationItem


_ROLE_MAP = {"system": "SYSTEM", "user": "HUMAN", "assistant": "ASSISTANT", "tool": "OBSERVATION"}
_OMNI_TOKENIZED = "_omni_tokenized"
_OMNI_NUM_SUPERVISED = "_omni_num_supervised"


@dataclass(frozen=True)
class LladaUniChatMarkers:
    """Wire-format strings for the GlmImage ``<role>`` understand template."""

    role_open: str = "<role>"
    role_close: str = "</role>"
    eos_token: str = "<|endoftext|>"
    understand_system: str = "You are a multimodal understanding assistant."

    def header(self, role: str) -> str:
        return self.role_open + _ROLE_MAP.get(role, role.upper()) + self.role_close


def _text_item(value: Any, role: str, *, loss_mask: int) -> ConversationItem:
    return ConversationItem(type="text", value=value, role=role, meta={"loss_mask": int(loss_mask)})


def apply_lladauni_chat_template(
    sample: list[ConversationItem],
    markers: LladaUniChatMarkers,
) -> list[ConversationItem]:
    """Apply the ``understand_image``-style ``<role>`` template (no ``<|role_end|>``)."""
    out: list[ConversationItem] = []
    items = [it for it in sample if not it.is_dummy]
    dummy_parts = [it for it in sample if it.is_dummy]

    sys_content = "".join(str(it.value) for it in items if it.role == "system" and it.type == "text")
    system = sys_content or markers.understand_system
    items = [it for it in items if it.role != "system"]

    first = True
    i = 0
    while i < len(items):
        role = items[i].role
        run = []
        while i < len(items) and items[i].role == role:
            run.append(items[i])
            i += 1

        is_answer = int(role == "assistant")
        if first:
            header = f"{markers.header('system')} {system} {markers.header(role)}"
            first = False
        else:
            header = markers.header(role)
        out.append(_text_item(header, role, loss_mask=0))

        for item in run:
            item_loss_mask = (
                int(item.meta["loss_mask"])
                if isinstance(item.meta, dict) and item.meta.get("loss_mask") is not None
                else is_answer
            )
            if item.type == "image":
                img_meta = dict(item.meta) if isinstance(item.meta, dict) else {}
                img_meta["loss_mask"] = item_loss_mask
                out.append(ConversationItem(type="image", value=item.value, role=role, meta=img_meta))
            elif item.type == "text":
                out.append(_text_item(str(item.value), role, loss_mask=item_loss_mask))
            else:
                raise ValueError(f"LLaDA2.0-Uni text encoder: unsupported part type {item.type!r}")

        if role == "assistant":
            out.append(_text_item(markers.eos_token, role, loss_mask=1))

    out.extend(dummy_parts)
    return out


def build_image_segment_ids(item: ConversationItem, tokenizer: Any, config: Any, device: torch.device) -> torch.Tensor:
    """Wrap an image item's VQ ids as ``<|image|><|reserved_token_h|><|reserved_token_w|><boi>[VQ…]<|/image|>``."""
    vq_ids = item.meta.get("llada2_uni_vq_ids")
    if vq_ids is None and isinstance(item.value, torch.Tensor) and item.value.dtype == torch.long:
        vq_ids = item.value
    grid = item.meta.get("llada2_uni_grid")
    if vq_ids is None or grid is None:
        raise RuntimeError(
            "LladaUniTextEncoder: image item missing VQ ids — the image_tokenizer.encode "
            "node must run before the text_encoder.encode node in the graph."
        )
    h, w = int(grid[0]), int(grid[1])
    vq_ids = vq_ids.to(device=device, dtype=torch.long).reshape(-1)
    if tokenizer is not None:
        prefix_ids = (
            tokenizer("<|image|>", add_special_tokens=False)["input_ids"]
            + tokenizer(f"<|reserved_token_{h}|>", add_special_tokens=False)["input_ids"]
            + tokenizer(f"<|reserved_token_{w}|>", add_special_tokens=False)["input_ids"]
            + tokenizer("<boi>", add_special_tokens=False)["input_ids"]
        )
        suffix_ids = tokenizer("<|/image|>", add_special_tokens=False)["input_ids"]
    else:
        prefix_ids = [
            int(config.image_start_token_id),
            int(config.reserved_token_base) + h,
            int(config.reserved_token_base) + w,
            int(config.boi_token_id),
        ]
        suffix_ids = [int(config.image_end_token_id)]
    prefix = torch.tensor(prefix_ids, device=device, dtype=torch.long)
    suffix = torch.tensor(suffix_ids, device=device, dtype=torch.long)
    return torch.cat([prefix, vq_ids, suffix], dim=0)


def prepare_llada2_uni_sample_training(
    sample: list[ConversationItem],
    *,
    tokenizer: Any,
    config: Any,
    markers: LladaUniChatMarkers,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> None:
    """Apply GlmImage chat template, splice VQ image spans, merge into one sequence, and apply dLLM masking."""
    parts = apply_lladauni_chat_template(sample, markers)
    id_chunks: list[torch.Tensor] = []
    answer_flags: list[bool] = []
    dummy_parts: list[ConversationItem] = []

    for part in parts:
        if part.is_dummy:
            dummy_parts.append(part)
            continue
        if part.type == "image":
            ids = build_image_segment_ids(part, tokenizer, config, device)
            loss_mask = int(part.meta.pop("loss_mask", 1 if part.role == "assistant" else 0))
            id_chunks.append(ids)
            answer_flags.extend([bool(loss_mask)] * int(ids.shape[0]))
        elif part.type == "text":
            text = str(part.value)
            loss_mask = int(part.meta.pop("loss_mask", 0))
            raw_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            ids = torch.tensor(raw_ids, dtype=torch.long).to(device=device, non_blocking=True)
            id_chunks.append(ids)
            answer_flags.extend([bool(loss_mask)] * len(raw_ids))

    if not id_chunks:
        ids = torch.zeros(1, dtype=torch.long, device=device)
        answer_cpu = torch.zeros(1, dtype=torch.bool)
    else:
        ids = torch.cat(id_chunks, dim=0)
        answer_cpu = torch.tensor(answer_flags, dtype=torch.bool)

    mask_eps = float(config.mask_eps)
    num_answer = int(answer_cpu.sum().item())
    mask_ratio = (1.0 - mask_eps) * float(torch.rand((), generator=generator)) + mask_eps
    loss_weight_cpu = torch.zeros(answer_cpu.shape, dtype=torch.float32)
    if num_answer == 0:
        corrupted_ids = ids
        masked_labels = torch.full_like(ids, IGNORE_INDEX)
        loss_weight = loss_weight_cpu.to(device=device, non_blocking=True)
        num_supervised = 0
    else:
        masked_cpu = (torch.rand(answer_cpu.shape, generator=generator) < mask_ratio) & answer_cpu
        num_supervised = int(masked_cpu.sum().item())
        loss_weight_cpu = loss_weight_cpu.masked_fill(masked_cpu, 1.0 / (mask_ratio * num_answer))
        masked_dev = masked_cpu.to(device=device, non_blocking=True)
        corrupted_ids = ids.masked_fill(masked_dev, int(config.mask_token_id))
        masked_labels = torch.where(masked_dev, ids, torch.full_like(ids, IGNORE_INDEX))
        loss_weight = loss_weight_cpu.to(device=device, non_blocking=True)

    merged_item = ConversationItem(
        type="text",
        value=corrupted_ids,
        role="assistant",
        meta={
            "labels": masked_labels,
            "loss_weight": loss_weight,
            "attention_mask": torch.ones(corrupted_ids.shape[0], dtype=torch.long, device=device),
            _OMNI_TOKENIZED: True,
            _OMNI_NUM_SUPERVISED: num_supervised,
        },
    )
    sample.clear()
    sample.append(merged_item)
    sample.extend(dummy_parts)


__all__ = [
    "_OMNI_NUM_SUPERVISED",
    "_OMNI_TOKENIZED",
    "LladaUniChatMarkers",
    "apply_lladauni_chat_template",
    "build_image_segment_ids",
    "prepare_llada2_uni_sample_training",
]
