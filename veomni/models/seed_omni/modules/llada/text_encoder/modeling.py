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

"""LLaDA word-token embedding + LM head + masked-diffusion FSM.

Owns ``embed_tokens`` and (when untied) ``lm_head`` via :class:`TextEncoder`:
when ``tie_word_embeddings=True``, both ``encode`` and ``decode`` share the
single ``embed_tokens`` table through ``embed_tokens.project``; when untied,
``lm_head`` is a separate ``nn.Linear``.

In training, the graph calls ``.encode`` before the backbone (``llada_llm`` /
``llada_moe_llm``) and ``.decode`` after it to compute the in-place masked CE
sum over masked positions. In inference, ``generate`` manages the partially
decoded row ``_diff_x``: each FSM step embeds ``_diff_x`` for the backbone, and
on the next pass projects the backbone's ``llada_hidden_states`` to commit the
most confident masked positions until ``text_done``.
"""

from __future__ import annotations

from typing import Any

import torch

from ......utils.constants import IGNORE_INDEX
from .....loss_utils.dllm import dllm_masked_cross_entropy
from ....graphs.generation_graph import FSM_SIGNAL_KEY
from ...text_encoder.modeling import TextEncoder
from .configuration import LladaTextEncoderConfig
from .processing import LladaTextEncoderPreprocessor


#: Emitted when the masked span is fully decoded (or truncated by EOS).
SIGNAL_TEXT_DONE = "text_done"


class LladaTextEncoder(TextEncoder):
    """Word-token embedding + LM head + low-confidence remasking FSM for LLaDA / LLaDA-MoE."""

    config_class = LladaTextEncoderConfig
    preprocessor_class = LladaTextEncoderPreprocessor
    base_model_prefix = "llada_text_encoder"
    SIGNAL_TEXT_DONE = SIGNAL_TEXT_DONE

    def __init__(self, config: LladaTextEncoderConfig):
        super().__init__(config)
        self._reset_diffusion_state()

    @property
    def tokenizer(self) -> Any:
        return getattr(self, "_tokenizer", None)

    @tokenizer.setter
    def tokenizer(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer

    @property
    def _eos_token_id(self) -> int | None:
        """EOS token id read dynamically off ``_tokenizer`` bound by ``bind_module_assets``."""
        tokenizer = getattr(self, "_tokenizer", None)
        eos = getattr(tokenizer, "eos_token_id", None)
        if isinstance(eos, (list, tuple)):
            eos = eos[0] if eos else None
        return int(eos) if eos is not None else None

    def _reset_diffusion_state(self) -> None:
        self._diff_x: torch.Tensor | None = None
        self._diff_prompt_len: int = 0
        self._diff_gen_len: int = 0
        self._diff_steps: int = 0
        self._diff_step: int = 0
        self._diff_num_transfer: list[int] = []
        self._diff_done: bool = False

    def reset_local_inference_state(self) -> None:
        super().reset_local_inference_state()
        self._reset_diffusion_state()

    def encode(
        self,
        input_ids: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Embed ``input_ids`` preserving the leading batch axis ``[B, L, H]``."""
        del kwargs
        if input_ids is None:
            raise ValueError("LladaTextEncoder.encode requires `input_ids`.")
        ids = input_ids.unsqueeze(0) if input_ids.dim() == 1 else input_ids
        embeds = self.embed_tokens(ids)
        return {"inputs_embeds": embeds}

    def decode(
        self,
        hidden_states: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        loss_weight: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Compute the local weighted masked-CE sum ``sum_i w_i * CE_i`` over masked positions.

        Projects only the masked rows (matching ``dllm_lm_head_loss``) so a
        126k-vocab training step never materializes full ``[B, L, V]`` logits.
        """
        del kwargs
        if hidden_states is None:
            raise ValueError("LladaTextEncoder.decode requires `hidden_states`.")
        if (labels is None) != (loss_weight is None):
            raise ValueError(
                "LLaDA is trained with the masked-diffusion objective: pass `labels` and `loss_weight` together."
            )
        loss: torch.Tensor | None = None
        logits: torch.Tensor | None = None
        if labels is not None:
            if labels.shape != hidden_states.shape[:-1] or loss_weight.shape != labels.shape:
                raise ValueError(
                    f"`labels` {tuple(labels.shape)} and `loss_weight` {tuple(loss_weight.shape)} must match "
                    f"the hidden states' token axes {tuple(hidden_states.shape[:-1])}."
                )
            selected = labels != IGNORE_INDEX
            if bool(selected.any()):
                sel_logits = self._project(hidden_states[selected])
                loss = dllm_masked_cross_entropy(
                    sel_logits,
                    labels[selected],
                    loss_weight[selected],
                    ignore_index=IGNORE_INDEX,
                    reduction="sum",
                )
            else:
                # Keep one row connected through `_project` so FSDP2 collectives
                # and backward stay intact when a draw masks zero tokens.
                anchor = hidden_states.reshape(-1, hidden_states.size(-1))[:1]
                loss = self._project(anchor).sum() * 0.0
        else:
            logits = self._project(hidden_states)
        return {"_loss": loss, "loss": loss, "logits": logits}

    # ── Low-confidence remasking FSM ──────────────────────────────────────────

    @staticmethod
    def _make_num_transfer_schedule(gen_len: int, steps: int) -> list[int]:
        """Front-loaded per-step transfer counts summing to ``gen_len``."""
        base, rem = divmod(gen_len, steps)
        return [base + 1 if index < rem else base for index in range(steps)]

    def _prompt_ids(self, conversation_list: Any) -> torch.Tensor:
        items = conversation_list or []
        if items and not isinstance(items[0], (list, tuple)):
            items = [items]
        for sample in items:
            chunks: list[torch.Tensor] = []
            for item in sample:
                if getattr(item, "type", None) != "text":
                    continue
                value = getattr(item, "value", None)
                if isinstance(value, dict) and "input_ids" in value:
                    chunks.append(value["input_ids"].to(device=self.device, dtype=torch.long).reshape(-1))
            if chunks:
                return torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]
        raise ValueError(
            "LladaTextEncoder.generate: no tokenized text prompt in the carrier. The module's preprocessor must run "
            "before the FSM; check that `data_type: seedomni` and `processing.py` are both wired."
        )

    def _embed_current_row(self) -> dict[str, Any]:
        x = self._diff_x
        if x is None:
            raise RuntimeError("LladaTextEncoder: embed requested without an initialised denoising row.")
        return {"inputs_embeds": self.encode(x.unsqueeze(0))["inputs_embeds"]}

    def _diffusion_init(
        self,
        conversation_list: Any,
        generation_kwargs: dict[str, Any] | None,
    ) -> dict[str, Any]:
        gk = generation_kwargs or {}
        gen_length = int(gk.get("gen_length", 256))
        steps = max(1, int(gk.get("diffusion_steps", gk.get("steps", gen_length))))
        prompt_ids = self._prompt_ids(conversation_list)
        prompt_len = int(prompt_ids.numel())
        mask_id = int(self.config.mask_token_id)
        x = torch.full((prompt_len + gen_length,), mask_id, dtype=torch.long, device=self.device)
        x[:prompt_len] = prompt_ids

        self._diff_x = x
        self._diff_prompt_len = prompt_len
        self._diff_gen_len = gen_length
        self._diff_steps = steps
        self._diff_step = 0
        self._diff_num_transfer = self._make_num_transfer_schedule(gen_length, steps)
        self._diff_done = False
        return self._embed_current_row()

    def _diffusion_step(
        self,
        llada_logits: torch.Tensor | None,
        generation_kwargs: dict[str, Any] | None,
    ) -> dict[str, Any]:
        del generation_kwargs
        if llada_logits is None:
            raise RuntimeError("LladaTextEncoder.generate expects `llada_hidden_states` or `llada_logits` after init.")
        logits = llada_logits.squeeze(0) if llada_logits.dim() == 3 else llada_logits
        start = self._diff_prompt_len
        span = logits[start:].float()
        xb = self._diff_x[start:]
        mask_id = int(self.config.mask_token_id)
        active = xb == mask_id

        x0 = span.argmax(dim=-1)
        probs = torch.softmax(span, dim=-1)
        confidence = probs.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
        neg_inf = torch.finfo(confidence.dtype).min
        confidence = torch.where(active, confidence, torch.full_like(confidence, neg_inf))

        num_to_transfer = (
            self._diff_num_transfer[self._diff_step]
            if self._diff_step < len(self._diff_num_transfer)
            else int(active.sum().item())
        )
        kk = min(num_to_transfer, int(active.sum().item()))
        if kk > 0:
            chosen = torch.topk(confidence, kk).indices
            xb = xb.clone()
            xb[chosen] = x0[chosen].to(xb.dtype)
            self._diff_x[start:] = xb

        self._diff_step += 1
        finished = self._diff_step >= self._diff_steps or not bool((self._diff_x[start:] == mask_id).any())
        if not finished:
            eos_id = self._eos_token_id
            if eos_id is not None:
                gen = self._diff_x[start:]
                eos_hits = (gen == eos_id).nonzero(as_tuple=True)[0]
                if len(eos_hits) > 0 and bool((gen[: eos_hits[0]] != mask_id).all()):
                    finished = True
        if finished:
            return self._finish_diffusion()

        return self._embed_current_row()

    def _finish_diffusion(self) -> dict[str, Any]:
        gen_ids = self._diff_x[self._diff_prompt_len :].tolist()
        mask_id = int(self.config.mask_token_id)
        eos_id = self._eos_token_id
        if mask_id in gen_ids:
            gen_ids = gen_ids[: gen_ids.index(mask_id)]
        if eos_id is not None and eos_id in gen_ids:
            gen_ids = gen_ids[: gen_ids.index(eos_id)]
        tokenizer = self.tokenizer
        text = tokenizer.decode(gen_ids, skip_special_tokens=True) if tokenizer is not None else ""
        self._diff_done = True
        return {
            FSM_SIGNAL_KEY: SIGNAL_TEXT_DONE,
            "generated": {"type": "text", "value": text, "meta": {"token_ids": gen_ids}},
            # Signal the downstream backbone node to skip its forward on this terminal pass.
            "inputs_embeds": None,
            "llada_hidden_states": None,
        }

    def generate(
        self,
        conversation_list: Any = None,
        llada_hidden_states: torch.Tensor | None = None,
        llada_logits: torch.Tensor | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """One FSM pass: embed the initial masked row, or project & commit one denoising step."""
        del kwargs
        if self._diff_x is None:
            return self._diffusion_init(conversation_list, generation_kwargs)
        if llada_logits is None and llada_hidden_states is not None:
            llada_logits = self._project(llada_hidden_states.to(self.device))
        return self._diffusion_step(llada_logits, generation_kwargs)

    def finalize(self, *, ctx: dict[str, Any]) -> dict[str, Any]:
        del ctx
        if self._diff_x is None:
            return {}
        self._diff_done = True
        return self._finish_diffusion()


__all__ = ["LladaTextEncoder", "SIGNAL_TEXT_DONE"]
