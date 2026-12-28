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

"""LLaDA2.0-Uni word-token embedding + untied LM head + block-diffusion FSM."""

from __future__ import annotations

import re
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.tensor import DTensor

from veomni.distributed.parallel_state import get_parallel_state, is_parallel_state_initialized
from veomni.distributed.sequence_parallel.loss import reduce_sequence_parallel_loss
from veomni.ops import VeomniOp
from veomni.utils.constants import IGNORE_INDEX
from veomni.utils.tensor_utils import naflatten

from ....graphs.generation_graph import FSM_SIGNAL_KEY
from ....mixins.training_module_mixin import post_forward, pre_forward
from ....utils.conversation import ConversationItem
from ...text_encoder.modeling import TextEncoder
from .chat_template import (
    _OMNI_NUM_SUPERVISED,
    _OMNI_TOKENIZED,
    LladaUniChatMarkers,
    prepare_llada2_uni_sample_training,
)
from .configuration import LladaUniTextEncoderConfig
from .processing import LladaUniTextEncoderPreprocessor


SIGNAL_TEXT_DONE = "text_done"
SIGNAL_VQ_DONE = "vq_done"
SIGNAL_THINK_DONE = "think_done"


class LladaUniTextEncoder(TextEncoder):
    """Unified-vocab embedding + untied LM head + block-diffusion generation for LLaDA2.0-Uni."""

    config_class = LladaUniTextEncoderConfig
    preprocessor_class = LladaUniTextEncoderPreprocessor
    _supports_sdpa = True
    _supports_flash_attn = True
    _supports_flex_attn = True
    _supports_attention_backend = True

    UNDERSTAND_SYSTEM = "You are a multimodal understanding assistant."
    T2I_SYSTEM = "You are a text-to-image generation assistant."
    THINK_SYSTEM = "You are a text-to-image generation assistant with a thinking process."
    EDIT_SYSTEM = "You are an image editing assistant."
    SIGNAL_VQ_DONE = SIGNAL_VQ_DONE
    SIGNAL_THINK_DONE = SIGNAL_THINK_DONE

    def __init__(self, config: LladaUniTextEncoderConfig):
        super().__init__(config)
        self._eos_token_id: int | None = None
        self._chat_markers = LladaUniChatMarkers()
        self._micro_batch_num_samples: int = 1
        self._generator: torch.Generator | None = None
        self._weighted_ce_chunk = VeomniOp("cross_entropy_loss", "weighted", "chunk_loss")
        self._weighted_ce_eager = VeomniOp("cross_entropy_loss", "weighted", "eager")
        self._reset_diffusion_state()

    def _sampling_generator(self) -> torch.Generator:
        if self._generator is None:
            self._generator = torch.Generator(device="cpu")
            dp_rank = get_parallel_state().dp_rank if is_parallel_state_initialized() else 0
            self._generator.manual_seed(int(getattr(self.config, "mask_seed", 0)) + dp_rank)
        return self._generator

    def rng_state_dict(self) -> dict[str, torch.Tensor]:
        """Sampling RNG state to checkpoint per rank; see :meth:`OmniModuleRuntime.extra_state`."""
        return {"generator": self._sampling_generator().get_state()}

    def load_rng_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self._sampling_generator().set_state(state["generator"])

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    @tokenizer.setter
    def tokenizer(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        self._eos_token_id = (
            int(tokenizer.eos_token_id) if getattr(tokenizer, "eos_token_id", None) is not None else None
        )

    def _embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    @pre_forward("encode")
    def encode_pre(
        self,
        conversation_list: list[list[ConversationItem]] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        return super().encode_pre(conversation_list)

    @post_forward("encode")
    def encode_post(self, **outputs: Any) -> dict[str, Any]:
        return super().encode_post(**outputs)

    def _prepare_encode_inputs(
        self,
        conversation_list: list[list[ConversationItem]] | None,
    ) -> torch.Tensor:
        input_ids: list[torch.Tensor] = []
        self._encode_batch_shape = None
        for sample in conversation_list or []:
            if not (sample and sample[0].meta.get(_OMNI_TOKENIZED)):
                prepare_llada2_uni_sample_training(
                    sample,
                    tokenizer=self._tokenizer,
                    config=self.config,
                    markers=self._chat_markers,
                    device=self.device,
                    generator=self._sampling_generator(),
                )
            input_ids.extend(part.value for part in sample if part.type == "text" and not part.is_dummy)
        flat_ids, self._encode_batch_shape = naflatten(input_ids)
        return flat_ids.to(self.device, non_blocking=True)

    @pre_forward("decode")
    def decode_pre(
        self,
        conversation_list: list[list[ConversationItem]] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        self._conversation_carrier = conversation_list
        hidden_states, labels, loss_weight, has_selected = self._prepare_dllm_decode_inputs(conversation_list)
        num_samples = sum(
            1
            for sample in (conversation_list or [])
            if any(not part.is_dummy and part.type == "text" for part in sample)
        )
        self._micro_batch_num_samples = num_samples
        return {
            "hidden_states": hidden_states,
            "labels": labels,
            "loss_weight": loss_weight,
            "num_samples": num_samples,
            "has_selected": has_selected,
        }

    @post_forward("decode")
    def decode_post(self, loss: torch.Tensor | None, logits: torch.Tensor | None) -> dict[str, Any]:
        if isinstance(loss, torch.Tensor):
            num_samples = max(int(self._micro_batch_num_samples), 0)
            local_n = torch.tensor(num_samples, dtype=torch.long, device=loss.device)
            if is_parallel_state_initialized() and dist.is_available() and dist.is_initialized():
                ps = get_parallel_state()
                fsdp_group = ps.fsdp_group
                if fsdp_group is not None:
                    loss = reduce_sequence_parallel_loss(loss, local_n.clone(), group=fsdp_group)
                    global_n = local_n.clone()
                    dist.all_reduce(global_n, op=dist.ReduceOp.SUM, group=fsdp_group)
                    sp_size = max(int(getattr(ps, "sp_size", 1) or 1), 1)
                    if sp_size > 1:
                        global_n = global_n // sp_size
                else:
                    global_n = local_n
            else:
                global_n = local_n
            out = super().decode_post(loss=loss, logits=logits)
            out["_loss_tokens"] = global_n
            return out
        return super().decode_post(loss=loss, logits=logits)

    def _prepare_dllm_decode_inputs(
        self,
        conversation_list: list[list[ConversationItem]] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool | None]:
        hidden_chunks: list[torch.Tensor] = []
        label_chunks: list[torch.Tensor] = []
        weight_chunks: list[torch.Tensor] = []
        all_have_host_count = True
        total_supervised = 0

        for sample in conversation_list or []:
            for part in sample:
                if part.is_dummy or part.type != "text":
                    continue
                hidden_states = part.value
                if hidden_states.dim() == 3:
                    hidden_states = hidden_states.squeeze(0)
                labels = part.meta["labels"]
                loss_weight = part.meta["loss_weight"]
                assert labels.shape[0] == hidden_states.shape[0]
                hidden_chunks.append(hidden_states)
                label_chunks.append(labels)
                weight_chunks.append(loss_weight)
                if _OMNI_NUM_SUPERVISED in part.meta:
                    total_supervised += int(part.meta[_OMNI_NUM_SUPERVISED])
                else:
                    all_have_host_count = False

        hidden_states = torch.cat(hidden_chunks, dim=0)
        labels = torch.cat(label_chunks, dim=0).to(device=hidden_states.device, non_blocking=True)
        loss_weight = torch.cat(weight_chunks, dim=0).to(device=hidden_states.device, non_blocking=True)
        has_selected = (total_supervised > 0) if (all_have_host_count and hidden_chunks) else None
        return hidden_states, labels, loss_weight, has_selected

    def decode(
        self,
        hidden_states: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        loss_weight: torch.Tensor | None = None,
        num_samples: int = 1,
        has_selected: bool | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        loss: torch.Tensor | None = None
        logits: torch.Tensor | None = None
        if labels is not None and loss_weight is not None:
            selected = labels != IGNORE_INDEX
            has_targets = bool(selected.any()) if has_selected is None else bool(has_selected)
            if has_targets:
                if (
                    type(self.lm_head) is nn.Linear
                    and self.lm_head.bias is None
                    and not isinstance(self.lm_head.weight, DTensor)
                ):
                    weighted_sum = self._weighted_ce_chunk(
                        hidden_states[selected],
                        labels[selected],
                        self.lm_head.weight,
                        loss_weight[selected],
                        ignore_index=IGNORE_INDEX,
                    )
                else:
                    sel_logits = self._project(hidden_states[selected])
                    weighted_sum = self._weighted_ce_eager(
                        sel_logits,
                        labels[selected],
                        sel_logits.new_empty(0),
                        loss_weight[selected],
                        ignore_index=IGNORE_INDEX,
                    )
            else:
                weighted_sum = self._project(hidden_states[:1]).sum() * 0.0
            # In SeedOmni SP, `llada2_uni_llm.forward_post` already gathered the full
            # sequence onto every rank in the SP group, so `weighted_sum` is
            # already the whole SP group's sum and dividing by `num_samples` directly
            # matches FSDP's 1/(dp*sp) averaging across the SP replicas.
            loss = weighted_sum * 0.0 if num_samples <= 0 else weighted_sum / int(num_samples)
        else:
            logits = self._project(hidden_states)
        return {"loss": loss, "logits": logits}

    # ── Block-diffusion inference state & FSM ──────────────────────────────────

    def _reset_diffusion_state(self) -> None:
        self._diff_x: torch.Tensor | None = None
        self._diff_prompt_len: int = 0
        self._diff_gen_len: int = 0
        self._diff_requested_gen_len: int = 0
        self._diff_block_length: int = 0
        self._diff_num_blocks: int = 0
        self._diff_steps_per_block: int = 0
        self._diff_block_idx: int = 0
        self._diff_step_in_block: int = 0
        self._diff_total_length: int = 0
        self._diff_num_transfer: list[int] = []
        self._diff_attn: torch.Tensor | None = None
        self._diff_done: bool = False
        self._infer_phase: str = "text"
        self._t2i_conv: Any = None
        self._t2i_uncond: torch.Tensor | None = None
        self._t2i_pad_len: int = 0
        self._t2i_pos: torch.Tensor | None = None
        self._t2i_cfg_scale: float = 4.0
        self._t2i_cfg_rescale: float = 0.7
        self._t2i_grid: tuple = (0, 0)
        self._t2i_n: int = 0
        self._edit_ut: torch.Tensor | None = None
        self._edit_ui: torch.Tensor | None = None
        self._edit_pad_t: int = 0
        self._edit_pad_i: int = 0
        self._edit_cfg_text: float = 4.0
        self._edit_cfg_image: float = 0.0
        self._think_active: bool = False
        self._think_prefix: torch.Tensor | None = None
        self._think_text: str | None = None
        self._think_grid: tuple | None = None

    def reset_local_inference_state(self) -> None:
        super().reset_local_inference_state()
        self._reset_diffusion_state()

    @staticmethod
    def _make_num_transfer_schedule(gen_len: int, steps: int) -> list[int]:
        base, rem = divmod(gen_len, steps)
        return [base + 1 if i < rem else base for i in range(steps)]

    def _build_block_causal_mask(self, total_length: int, block_length: int) -> torch.Tensor:
        device = self.device
        blk = torch.arange(total_length, device=device) // block_length
        allow = blk.unsqueeze(0) <= blk.unsqueeze(1)
        return allow.unsqueeze(0).unsqueeze(0)

    def _i2t_emit(self) -> dict[str, Any]:
        bl = self._diff_block_length
        cwe = (self._diff_block_idx + 1) * bl
        embed_device = self.get_input_embeddings().weight.device
        embeds = self.encode(self._diff_x[:cwe].to(embed_device).unsqueeze(0))["inputs_embeds"].squeeze(0)
        return {"llada_inputs_embeds": embeds, "llada_attention_mask": self._diff_attn[:, :, :cwe, :cwe]}

    def _build_prompt_ids(self, conversation_list: list[ConversationItem] | None) -> torch.Tensor:
        tok = self._tokenizer
        device = self.device
        conv = [it for it in (conversation_list or []) if not it.is_dummy]

        def t(s: str) -> list[int]:
            return tok(s, add_special_tokens=False)["input_ids"]

        role_map = {
            "system": "SYSTEM",
            "user": "HUMAN",
            "human": "HUMAN",
            None: "HUMAN",
            "assistant": "ASSISTANT",
            "tool": "OBSERVATION",
        }

        has_system = any((it.role or "").lower() == "system" for it in conv)
        ids: list[int] = []
        if not has_system:
            ids += t(f"<role>SYSTEM</role> {self.UNDERSTAND_SYSTEM} ")

        current_role: str | None = None
        prev_was_image = False
        has_user_turn = False
        for it in conv:
            raw_role = it.role.lower() if isinstance(it.role, str) else it.role
            mapped_role = role_map.get(raw_role, "HUMAN")
            if mapped_role != current_role:
                if current_role == "HUMAN" and prev_was_image:
                    ids += t("\n")
                prefix = f"<role>{mapped_role}</role> " if mapped_role == "SYSTEM" else f"<role>{mapped_role}</role>"
                ids += t(prefix)
                current_role = mapped_role
                prev_was_image = False
                if mapped_role == "HUMAN":
                    has_user_turn = True

            if it.type == "image":
                vq = it.meta.get("llada2_uni_vq_ids")
                grid = it.meta.get("llada2_uni_grid")
                if vq is None or grid is None:
                    raise RuntimeError(
                        "LladaUniTextEncoder: image item missing VQ ids — the image_tokenizer must run first."
                    )
                h, w = int(grid[0]), int(grid[1])
                ids += t("<|image|>") + t(f"<|reserved_token_{h}|>") + t(f"<|reserved_token_{w}|>") + t("<boi>")
                ids += vq.to(torch.long).reshape(-1).tolist()
                ids += t("<|/image|>")
                prev_was_image = True
            elif it.type == "text":
                text = str(it.value)
                if prev_was_image and not text.startswith("\n"):
                    ids += t("\n")
                if text:
                    ids += t(text)
                prev_was_image = False

        if not has_user_turn and current_role is None:
            ids += t("<role>HUMAN</role>\n")
        elif current_role == "HUMAN" and prev_was_image:
            ids += t("\n")
        ids += t("<role>ASSISTANT</role>")
        return torch.tensor(ids, dtype=torch.long, device=device)

    def _diffusion_init(
        self,
        conversation_list: list[ConversationItem] | None,
        generation_kwargs: dict[str, Any] | None,
    ) -> dict[str, Any]:
        gk = generation_kwargs or {}
        block_length = int(gk.get("block_length", 32))
        gen_length = int(gk.get("gen_length", 256))
        steps = int(gk.get("diffusion_steps", gk.get("steps", 32)))

        prompt_ids = self._build_prompt_ids(conversation_list).to(self.device)
        prompt_len = int(prompt_ids.shape[0])
        mask_id = int(self.config.mask_token_id)
        num_blocks = (prompt_len + gen_length + block_length - 1) // block_length
        total_length = num_blocks * block_length
        x = torch.full((total_length,), mask_id, dtype=torch.long, device=self.device)
        x[:prompt_len] = prompt_ids

        self._diff_x = x
        self._diff_prompt_len = prompt_len
        self._diff_gen_len = total_length - prompt_len
        self._diff_requested_gen_len = gen_length
        self._diff_block_length = block_length
        self._diff_num_blocks = num_blocks
        self._diff_total_length = total_length
        self._diff_steps_per_block = max(1, steps)
        self._diff_block_idx = prompt_len // block_length
        self._diff_step_in_block = 0
        self._diff_num_transfer = self._make_num_transfer_schedule(block_length, max(1, steps))
        self._diff_attn = self._build_block_causal_mask(total_length, block_length)
        self._diff_done = False
        self._infer_phase = "text"
        return self._i2t_emit()

    def _diffusion_step(
        self,
        llada_hidden: torch.Tensor | None,
        generation_kwargs: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if llada_hidden is None:
            raise RuntimeError("llada2_uni_text_encoder.generate expects `llada_hidden` from the backbone after init.")
        hidden = llada_hidden.squeeze(0) if llada_hidden.dim() == 3 else llada_hidden

        bl = self._diff_block_length
        b = self._diff_block_idx
        start, end = b * bl, (b + 1) * bl
        logits = self.decode(hidden_states=hidden[-bl:])["logits"].float()
        dev = logits.device
        mask_id = int(self.config.mask_token_id)
        logits[:, mask_id] = float("-inf")
        xb = self._diff_x[start:end].to(dev)
        generated = torch.arange(start, end, device=dev) >= self._diff_prompt_len
        active = (xb == mask_id) & generated

        x0 = logits.argmax(dim=-1)
        probs = torch.softmax(logits, dim=-1)
        x0_p = probs.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
        neg_inf = torch.finfo(x0_p.dtype).min
        confidence = torch.where(active, x0_p, torch.full_like(x0_p, neg_inf))

        num_to_transfer = int(self._diff_num_transfer[self._diff_step_in_block])
        threshold = float((generation_kwargs or {}).get("threshold", 0.95))
        high_conf = (confidence > threshold) & active
        if num_to_transfer > 0 and int(high_conf.sum().item()) >= num_to_transfer:
            transfer = high_conf
        else:
            transfer = torch.zeros_like(active)
            kk = min(num_to_transfer, int(active.sum().item()))
            if kk > 0:
                idx = torch.topk(confidence, kk).indices
                transfer[idx] = True
        if bool(transfer.any()):
            xb = xb.clone()
            xb[transfer] = x0[transfer].to(xb.dtype)
            self._diff_x[start:end] = xb.to(self._diff_x.device)

        self._diff_step_in_block += 1
        remaining_generated = (self._diff_x[start:end] == mask_id) & generated.to(self._diff_x.device)
        block_done = (
            self._diff_step_in_block >= self._diff_steps_per_block or int(remaining_generated.sum().item()) == 0
        )
        if block_done:
            self._diff_block_idx += 1
            self._diff_step_in_block = 0

        eos_id = self._eos_token_id if self._eos_token_id is not None else 156892
        gen_end = self._diff_prompt_len + (self._diff_requested_gen_len or self._diff_gen_len)
        gen = self._diff_x[self._diff_prompt_len : gen_end]
        eos_pos = (gen == eos_id).nonzero(as_tuple=True)[0]
        finished = self._diff_block_idx >= self._diff_num_blocks
        if len(eos_pos) > 0 and bool((gen[: eos_pos[0]] != mask_id).all()):
            finished = True
        if self._think_active and not finished:
            boi_id = int(self.config.boi_token_id)
            boi_pos = (gen == boi_id).nonzero(as_tuple=True)[0]
            if len(boi_pos) > 0 and bool((gen[: boi_pos[0]] != mask_id).all()):
                finished = True
        if finished:
            if self._think_active:
                return self._think_finish()
            return self._finish_diffusion()
        return self._i2t_emit()

    def _finish_diffusion(self) -> dict[str, Any]:
        eos_id = self._eos_token_id if self._eos_token_id is not None else 156892
        gen_end = self._diff_prompt_len + (self._diff_requested_gen_len or self._diff_gen_len)
        gen_ids = self._diff_x[self._diff_prompt_len : gen_end].tolist()
        if eos_id in gen_ids:
            gen_ids = gen_ids[: gen_ids.index(eos_id)]
        text = self._tokenizer.decode(gen_ids, skip_special_tokens=True)
        self._diff_done = True
        return {
            FSM_SIGNAL_KEY: SIGNAL_TEXT_DONE,
            "generated": {"type": "text", "value": text, "meta": {"token_ids": gen_ids}},
        }

    def finalize(self, *, ctx: dict[str, Any]) -> dict[str, Any]:
        del ctx
        if self._diff_x is None or self._diff_done:
            return {}
        if self._infer_phase == "vq":
            self._diff_done = True
            return {}
        return {"generated": self._finish_diffusion()["generated"]}

    # ── Thinking-mode T2I & CFG VQ generation (T2I / Edit) ─────────────────────

    def _think_prompt_ids(self, conversation_list, gk) -> torch.Tensor:
        tok = self._tokenizer
        prompt = (gk or {}).get("prompt")
        if prompt is None:
            prompt = " ".join(
                str(it.value)
                for it in (conversation_list or [])
                if it.type == "text" and it.role in ("user", "human", None)
            ).strip()

        def t(s: str) -> list[int]:
            return tok(s, add_special_tokens=False)["input_ids"]

        ids = (
            t(f"<role>SYSTEM</role> {self.THINK_SYSTEM} <role>HUMAN</role>") + t(prompt) + t("<role>ASSISTANT</role>")
        )
        return torch.tensor(ids, dtype=torch.long)

    def _think_init(self, conversation_list, generation_kwargs) -> dict[str, Any]:
        gk = generation_kwargs or {}
        block_length = int(gk.get("block_length", 32))
        gen_length = int(gk.get("thinking_gen_length", 4096))
        steps = int(gk.get("thinking_steps", gk.get("diffusion_steps", 32)))
        mask_id = int(self.config.mask_token_id)

        prompt_ids = self._think_prompt_ids(conversation_list, gk).to(self.device)
        prompt_len = int(prompt_ids.shape[0])
        num_blocks = (prompt_len + gen_length + block_length - 1) // block_length
        total_length = num_blocks * block_length
        x = torch.full((total_length,), mask_id, dtype=torch.long, device=self.device)
        x[:prompt_len] = prompt_ids

        self._diff_x = x
        self._diff_prompt_len = prompt_len
        self._diff_gen_len = total_length - prompt_len
        self._diff_requested_gen_len = gen_length
        self._diff_block_length = block_length
        self._diff_num_blocks = num_blocks
        self._diff_total_length = total_length
        self._diff_steps_per_block = max(1, steps)
        self._diff_block_idx = prompt_len // block_length
        self._diff_step_in_block = 0
        self._diff_num_transfer = self._make_num_transfer_schedule(block_length, max(1, steps))
        self._diff_attn = self._build_block_causal_mask(total_length, block_length)
        self._diff_done = False
        self._think_active = True
        self._infer_phase = "think"
        return self._i2t_emit()

    def _parse_header_grid(self, seq: torch.Tensor, boi_pos: int):
        if boi_pos < 2:
            return None

        def _to_int(tid: int):
            m = re.search(r"reserved_token_(\d+)", self._tokenizer.decode([int(tid)]))
            return int(m.group(1)) if m else None

        gh = _to_int(seq[boi_pos - 2].item())
        gw = _to_int(seq[boi_pos - 1].item())
        return (gh, gw) if (gh and gw) else None

    def _think_step(self, llada_hidden, generation_kwargs) -> dict[str, Any]:
        return self._diffusion_step(llada_hidden, generation_kwargs)

    def _think_finish(self) -> dict[str, Any]:
        boi_id = int(self.config.boi_token_id)
        seq = self._diff_x
        boi_pos_t = (seq == boi_id).nonzero(as_tuple=True)[0]
        if len(boi_pos_t) == 0:
            raise RuntimeError(
                "llada2_uni thinking-T2I: the thinking trace produced no <boi> token — "
                "increase thinking_gen_length or adjust the prompt."
            )
        boi_pos = int(boi_pos_t[0].item())
        grid = self._parse_header_grid(seq, boi_pos)
        if grid is None:
            raise RuntimeError(
                "llada2_uni thinking-T2I: <boi> was not preceded by a valid "
                "<|image|><|reserved_token_h|><|reserved_token_w|> header."
            )
        self._think_prefix = seq[: boi_pos + 1].detach().clone()
        thinking_ids = seq[self._diff_prompt_len : boi_pos].tolist()
        self._think_text = self._tokenizer.decode(thinking_ids, skip_special_tokens=True)
        self._think_active = False
        self._think_grid = grid
        self._diff_x = None
        return {
            FSM_SIGNAL_KEY: self.SIGNAL_THINK_DONE,
            "generated": {"type": "text", "value": self._think_text},
        }

    def generate(
        self,
        conversation_list: list[ConversationItem] | None = None,
        llada_hidden: torch.Tensor | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        gk = generation_kwargs or {}
        task = gk.get("task")
        infer_type = gk.get("infer_type")
        if task is None:
            if infer_type in ("infer_t2i", "infer_gen"):
                task = "t2i"
            elif infer_type == "infer_t2i_thinking":
                task = "t2i"
                gk = {**gk, "mode": "thinking"}
            elif infer_type == "infer_edit":
                task = "edit"

        if task == "t2i":
            if gk.get("mode") == "thinking" and self._think_prefix is None:
                if self._diff_x is None:
                    self._t2i_conv = conversation_list
                    return self._think_init(conversation_list, gk)
                return self._think_step(llada_hidden, gk)
            if self._diff_x is None:
                self._t2i_conv = conversation_list
                return self._t2i_init(conversation_list, gk)
            return self._t2i_step(llada_hidden, gk)
        if task == "edit":
            if self._diff_x is None:
                self._t2i_conv = conversation_list
                return self._edit_init(conversation_list, gk)
            return self._edit_step(llada_hidden, gk)

        if self._diff_x is None:
            return self._diffusion_init(conversation_list, gk)
        return self._diffusion_step(llada_hidden, gk)

    def _t2i_prompts(self, conversation_list, gk):
        tok = self._tokenizer
        gk = gk or {}
        prompt = gk.get("prompt")
        if prompt is None:
            prompt = " ".join(
                str(it.value)
                for it in (conversation_list or [])
                if it.type == "text" and it.role in ("user", "human", None)
            ).strip()
        image_h = int(gk.get("image_h", 1024))
        image_w = int(gk.get("image_w", 1024))
        if image_h <= 0 or image_w <= 0 or image_h % 32 != 0 or image_w % 32 != 0:
            raise ValueError(
                f"llada2_uni T2I requires positive image_h and image_w divisible by 32, got ({image_h}, {image_w})."
            )
        gh = (image_h // 2) // 16
        gw = (image_w // 2) // 16
        n = gh * gw

        def t(s: str) -> list[int]:
            return tok(s, add_special_tokens=False)["input_ids"]

        header = t("<|image|>") + t(f"<|reserved_token_{gh}|>") + t(f"<|reserved_token_{gw}|>") + t("<boi>")
        if self._think_prefix is not None:
            if self._think_grid is not None:
                gh, gw = self._think_grid
                n = gh * gw
                header = t("<|image|>") + t(f"<|reserved_token_{gh}|>") + t(f"<|reserved_token_{gw}|>") + t("<boi>")
            sys_ids = t(f"<role>SYSTEM</role> {self.THINK_SYSTEM} <role>HUMAN</role>")
            asst_ids = t("<role>ASSISTANT</role>")
            cond = self._think_prefix.tolist()
            unc = sys_ids + t("<uncondition>") + asst_ids + header
            return cond, unc, gh, gw, n
        sys_ids = t(f"<role>SYSTEM</role> {self.T2I_SYSTEM} <role>HUMAN</role>")
        asst_ids = t("<role>ASSISTANT</role>")
        cond = sys_ids + t(prompt) + asst_ids + header
        unc = sys_ids + t("<uncondition>") + asst_ids + header
        return cond, unc, gh, gw, n

    def _t2i_init(self, conversation_list, generation_kwargs):
        gk = generation_kwargs or {}
        block_length = int(gk.get("block_length", 32))
        steps = int(gk.get("diffusion_steps", gk.get("steps", 32)))
        device = self.device
        mask_id = int(self.config.mask_token_id)

        cond_l, unc_l, gh, gw, n = self._t2i_prompts(conversation_list, gk)
        cond = torch.tensor(cond_l, dtype=torch.long, device=device)
        unc = torch.tensor(unc_l, dtype=torch.long, device=device)
        prompt_len = int(cond.shape[0])
        num_blocks = (prompt_len + n + block_length - 1) // block_length
        total = num_blocks * block_length

        x = torch.full((total,), mask_id, dtype=torch.long, device=device)
        x[:prompt_len] = cond
        pad_len = max(0, prompt_len - int(unc.shape[0]))
        unc_padded = torch.full((prompt_len,), mask_id, dtype=torch.long, device=device)
        if pad_len >= 0 and unc.shape[0] <= prompt_len:
            unc_padded[prompt_len - unc.shape[0] :] = unc
        else:
            unc_padded[:] = unc[-prompt_len:]
            pad_len = 0

        self._diff_x = x
        self._diff_prompt_len = prompt_len
        self._diff_gen_len = n
        self._diff_block_length = block_length
        self._diff_num_blocks = num_blocks
        self._diff_total_length = total
        self._diff_block_idx = prompt_len // block_length
        self._diff_step_in_block = 0
        self._diff_steps_per_block = max(1, steps)
        self._diff_num_transfer = self._make_num_transfer_schedule(block_length, max(1, steps))
        self._t2i_uncond = unc_padded
        self._t2i_pad_len = pad_len
        self._t2i_cfg_scale = float(gk.get("cfg_scale", 4.0))
        self._t2i_cfg_rescale = float(gk.get("cfg_rescale", 0.7))
        self._t2i_grid = (gh, gw)
        self._t2i_n = n
        self._diff_attn = self._t2i_build_masks(total, block_length, pad_len)
        self._t2i_pos = self._t2i_build_pos(total, pad_len)
        self._diff_done = False
        self._infer_phase = "vq"
        return self._t2i_emit()

    def _t2i_build_masks(self, total: int, block_length: int, pad_len: int) -> torch.Tensor:
        blk = torch.arange(total, device=self.device) // block_length
        allow = blk.unsqueeze(0) <= blk.unsqueeze(1)
        cond_m = allow.clone()
        unc_m = allow.clone()
        if pad_len > 0:
            unc_m[:, :pad_len] = False
        return torch.stack([cond_m, unc_m]).unsqueeze(1)

    def _t2i_build_pos(self, total: int, pad_len: int) -> torch.Tensor:
        cond_pos = torch.arange(total, device=self.device)
        unc_pos = torch.cat(
            [
                torch.zeros(pad_len, dtype=torch.long, device=self.device),
                torch.arange(total - pad_len, device=self.device),
            ]
        )
        return torch.stack([cond_pos, unc_pos])

    def _t2i_emit(self) -> dict[str, Any]:
        bl = self._diff_block_length
        cwe = (self._diff_block_idx + 1) * bl
        embed_device = self.get_input_embeddings().weight.device
        cond_x = self._diff_x[:cwe]
        uncond_x = cond_x.clone()
        uncond_x[: self._diff_prompt_len] = self._t2i_uncond
        batch = torch.stack([cond_x, uncond_x]).to(embed_device)
        embeds = self.encode(batch)["inputs_embeds"]
        return {
            "llada_inputs_embeds": embeds,
            "llada_attention_mask": self._diff_attn[:, :, :cwe, :cwe],
            "llada_position_ids": self._t2i_pos[:, :cwe],
        }

    def _vq_image_logits(self, logits: torch.Tensor) -> torch.Tensor:
        offset = int(self.config.image_token_offset)
        codebook_size = int(getattr(self.config, "vq_codebook_size", getattr(self.config, "codebook_size", 16384)))
        logits[:, :offset] = float("-inf")
        upper = offset + codebook_size
        if upper < logits.shape[-1]:
            logits[:, upper:] = float("-inf")
        return logits

    def _vq_unmask(self, active: torch.Tensor, generation_kwargs) -> bool:
        bl = self._diff_block_length
        b = self._diff_block_idx
        start, end = b * bl, (b + 1) * bl
        active = active.to(self._diff_x.device)
        mask_id = int(self.config.mask_token_id)
        xb = self._diff_x[start:end]
        active_mask = xb == mask_id
        x0 = active.argmax(dim=-1)
        probs = torch.softmax(active, dim=-1)
        x0_p = probs.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
        neg_inf = torch.finfo(x0_p.dtype).min
        confidence = torch.where(active_mask, x0_p, torch.full_like(x0_p, neg_inf))

        num_to_transfer = int(self._diff_num_transfer[self._diff_step_in_block])
        threshold = float((generation_kwargs or {}).get("threshold", 0.95))
        high = (confidence > threshold) & active_mask
        if num_to_transfer > 0 and int(high.sum().item()) >= num_to_transfer:
            transfer = high
        else:
            transfer = torch.zeros_like(active_mask)
            kk = min(num_to_transfer, int(active_mask.sum().item()))
            if kk > 0:
                transfer[torch.topk(confidence, kk).indices] = True
        if bool(transfer.any()):
            xb = xb.clone()
            xb[transfer] = x0[transfer].to(xb.dtype)
            self._diff_x[start:end] = xb

        self._diff_step_in_block += 1
        block_done = (
            self._diff_step_in_block >= self._diff_steps_per_block
            or int((self._diff_x[start:end] == mask_id).sum().item()) == 0
        )
        if block_done:
            self._diff_block_idx += 1
            self._diff_step_in_block = 0

        img = self._diff_x[self._diff_prompt_len : self._diff_prompt_len + self._t2i_n]
        return int((img == mask_id).sum().item()) == 0 or self._diff_block_idx >= self._diff_num_blocks

    def _t2i_step(self, llada_hidden, generation_kwargs):
        if llada_hidden is None or llada_hidden.dim() != 3 or llada_hidden.size(0) != 2:
            raise RuntimeError("llada2_uni T2I expects batch-2 (cond/uncond) hidden states from the backbone.")
        bl = self._diff_block_length
        logits = self.decode(hidden_states=llada_hidden[:, -bl:, :])["logits"].float()
        cond_l, unc_l = logits[0], logits[1]

        active = unc_l + self._t2i_cfg_scale * (cond_l - unc_l)
        if self._t2i_cfg_rescale > 0:
            std_cond = cond_l.std(dim=-1, keepdim=True)
            std_cfg = active.std(dim=-1, keepdim=True)
            rescaled = active * (std_cond / (std_cfg + 1e-6))
            active = self._t2i_cfg_rescale * rescaled + (1.0 - self._t2i_cfg_rescale) * active

        active = self._vq_image_logits(active)
        if self._vq_unmask(active, generation_kwargs):
            return self._t2i_finish()
        return self._t2i_emit()

    def _t2i_finish(self) -> dict[str, Any]:
        img = self._diff_x[self._diff_prompt_len : self._diff_prompt_len + self._t2i_n].detach().to("cpu")
        self._diff_done = True
        conv = self._t2i_conv
        if conv is not None:
            conv.append(
                ConversationItem(
                    type="image",
                    value=None,
                    role="assistant",
                    meta={"llada2_uni_gen_vq_ids": img, "llada2_uni_gen_grid": self._t2i_grid},
                )
            )
        return {FSM_SIGNAL_KEY: self.SIGNAL_VQ_DONE, "conversation_list": conv}

    def _edit_prompts(self, conversation_list, gk):
        tok = self._tokenizer
        gk = gk or {}
        instruction = gk.get("prompt")
        if instruction is None:
            instruction = " ".join(
                str(it.value)
                for it in (conversation_list or [])
                if it.type == "text" and it.role in ("user", "human", None)
            ).strip()
        image_item = next((it for it in (conversation_list or []) if it.type == "image" and not it.is_dummy), None)
        if (
            image_item is None
            or not isinstance(image_item.meta, dict)
            or image_item.meta.get("llada2_uni_vq_ids") is None
        ):
            raise RuntimeError(
                "llada2_uni edit: source image VQ ids missing — the image_tokenizer must run first "
                "(expected meta['llada2_uni_vq_ids'] + meta['llada2_uni_grid'])."
            )
        src_vq = image_item.meta["llada2_uni_vq_ids"].to(torch.long).reshape(-1).tolist()
        grid = image_item.meta["llada2_uni_grid"]
        gh, gw = int(grid[0]), int(grid[1])
        n = gh * gw

        def t(s: str) -> list[int]:
            return tok(s, add_special_tokens=False)["input_ids"]

        header = t("<|image|>") + t(f"<|reserved_token_{gh}|>") + t(f"<|reserved_token_{gw}|>") + t("<boi>")
        soi = t("<|image|>")
        eoi = t("<|/image|>")
        sys_ids = t(f"<role>SYSTEM</role> {self.EDIT_SYSTEM} <role>HUMAN</role>")
        asst_ids = t("<role>ASSISTANT</role>")
        instr_ids = t(instruction)
        src_image = header + src_vq + eoi
        cond = sys_ids + src_image + instr_ids + asst_ids + header
        uncond_text = sys_ids + src_image + t("<uncondition>") + asst_ids + header
        uncond_img = sys_ids + soi + instr_ids + asst_ids + header
        return cond, uncond_text, uncond_img, gh, gw, n

    def _front_pad(self, token_list, prompt_len, mask_id):
        device = self.device
        t = torch.tensor(token_list, dtype=torch.long, device=device)
        length = int(t.shape[0])
        if length <= prompt_len:
            out = torch.full((prompt_len,), mask_id, dtype=torch.long, device=device)
            out[prompt_len - length :] = t
            return out, prompt_len - length
        return t[-prompt_len:].clone(), 0

    def _edit_init(self, conversation_list, generation_kwargs):
        gk = generation_kwargs or {}
        block_length = int(gk.get("block_length", 32))
        steps = int(gk.get("diffusion_steps", gk.get("steps", 8)))
        device = self.device
        mask_id = int(self.config.mask_token_id)

        cond_l, ut_l, ui_l, gh, gw, n = self._edit_prompts(conversation_list, gk)
        cond = torch.tensor(cond_l, dtype=torch.long, device=device)
        prompt_len = int(cond.shape[0])
        num_blocks = (prompt_len + n + block_length - 1) // block_length
        total = num_blocks * block_length

        x = torch.full((total,), mask_id, dtype=torch.long, device=device)
        x[:prompt_len] = cond
        ut_padded, pad_t = self._front_pad(ut_l, prompt_len, mask_id)
        ui_padded, pad_i = self._front_pad(ui_l, prompt_len, mask_id)

        self._diff_x = x
        self._diff_prompt_len = prompt_len
        self._diff_gen_len = n
        self._diff_block_length = block_length
        self._diff_num_blocks = num_blocks
        self._diff_total_length = total
        self._diff_block_idx = prompt_len // block_length
        self._diff_step_in_block = 0
        self._diff_steps_per_block = max(1, steps)
        self._diff_num_transfer = self._make_num_transfer_schedule(block_length, max(1, steps))
        self._edit_ut = ut_padded
        self._edit_ui = ui_padded
        self._edit_pad_t = pad_t
        self._edit_pad_i = pad_i
        self._edit_cfg_text = float(gk.get("cfg_text_scale", 4.0))
        self._edit_cfg_image = float(gk.get("cfg_image_scale", 0.0))
        self._t2i_cfg_rescale = float(gk.get("cfg_rescale", 0.7))
        self._t2i_grid = (gh, gw)
        self._t2i_n = n
        self._diff_attn = self._edit_build_masks(total, block_length, pad_t, pad_i)
        self._t2i_pos = self._edit_build_pos(total, pad_t, pad_i)
        self._diff_done = False
        self._infer_phase = "vq"
        return self._edit_emit()

    def _edit_build_masks(self, total: int, block_length: int, pad_t: int, pad_i: int) -> torch.Tensor:
        blk = torch.arange(total, device=self.device) // block_length
        allow = blk.unsqueeze(0) <= blk.unsqueeze(1)
        cond_m = allow.clone()
        ut_m = allow.clone()
        if pad_t > 0:
            ut_m[:, :pad_t] = False
        ui_m = allow.clone()
        if pad_i > 0:
            ui_m[:, :pad_i] = False
        return torch.stack([cond_m, ut_m, ui_m]).unsqueeze(1)

    def _edit_build_pos(self, total: int, pad_t: int, pad_i: int) -> torch.Tensor:
        def pp(pad: int) -> torch.Tensor:
            return torch.cat(
                [
                    torch.zeros(pad, dtype=torch.long, device=self.device),
                    torch.arange(total - pad, device=self.device),
                ]
            )

        return torch.stack([torch.arange(total, device=self.device), pp(pad_t), pp(pad_i)])

    def _edit_emit(self) -> dict[str, Any]:
        bl = self._diff_block_length
        cwe = (self._diff_block_idx + 1) * bl
        embed_device = self.get_input_embeddings().weight.device
        cond_x = self._diff_x[:cwe]
        ut_x = cond_x.clone()
        ut_x[: self._diff_prompt_len] = self._edit_ut
        ui_x = cond_x.clone()
        ui_x[: self._diff_prompt_len] = self._edit_ui
        batch = torch.stack([cond_x, ut_x, ui_x]).to(embed_device)
        embeds = self.encode(batch)["inputs_embeds"]
        return {
            "llada_inputs_embeds": embeds,
            "llada_attention_mask": self._diff_attn[:, :, :cwe, :cwe],
            "llada_position_ids": self._t2i_pos[:, :cwe],
        }

    def _edit_step(self, llada_hidden, generation_kwargs):
        if llada_hidden is None or llada_hidden.dim() != 3 or llada_hidden.size(0) != 3:
            raise RuntimeError(
                "llada2_uni edit expects batch-3 (full/no_text/no_img) hidden states from the backbone."
            )
        bl = self._diff_block_length
        logits = self.decode(hidden_states=llada_hidden[:, -bl:, :])["logits"].float()
        full_l, no_text_l, no_img_l = logits[0], logits[1], logits[2]

        active = no_text_l + self._edit_cfg_text * (full_l - no_text_l) + self._edit_cfg_image * (no_text_l - no_img_l)
        if self._t2i_cfg_rescale > 0:
            std_cond = full_l.std(dim=-1, keepdim=True)
            std_cfg = active.std(dim=-1, keepdim=True)
            rescaled = active * (std_cond / (std_cfg + 1e-6))
            active = self._t2i_cfg_rescale * rescaled + (1.0 - self._t2i_cfg_rescale) * active

        active = self._vq_image_logits(active)
        if self._vq_unmask(active, generation_kwargs):
            return self._t2i_finish()
        return self._edit_emit()


__all__ = [
    "LladaUniTextEncoder",
    "SIGNAL_TEXT_DONE",
    "SIGNAL_THINK_DONE",
    "SIGNAL_VQ_DONE",
]
