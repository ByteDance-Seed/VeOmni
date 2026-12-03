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

"""DiffusionGemma vocabulary module: scaled word embeddings, chunked soft-embeddings,
dual-path Eq. 13 chunked loss, and entropy-bounded block-diffusion generation FSM.

Multi-endpoint training graph::

    diffusion_gemma_text_encoder.encode
      -> diffusion_gemma_vision
      -> diffusion_gemma_llm.self_cond
      -> diffusion_gemma_text_encoder.soft_embed
      -> diffusion_gemma_llm.forward
      -> diffusion_gemma_text_encoder.decode
      -> end

Because ``_no_split_modules = []``, under FSDP2 (both ``fsdp_scope: module`` and
``fsdp_scope: model``) ``embed_tokens`` and optional ``lm_head`` unshard together
whenever ``call_graph_endpoint`` trampolines ``.encode``, ``.soft_embed``, or
``.decode`` through ``wrapped.__call__``.
"""

from __future__ import annotations

import contextlib
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ......distributed.parallel_state import get_parallel_state
from .....loss_utils.dllm import dllm_masked_cross_entropy
from .....transformers.diffusion_gemma import align_nemo
from .....transformers.diffusion_gemma.dg_sequence_parallel import sharded_ar_slice, sum_over_shards
from .....transformers.diffusion_gemma.generation import (
    EntropyBoundedSamplerConfig,
    _first_end_of_turn,
    acceptance_mask,
)
from .....transformers.diffusion_gemma.modeling_diffusion_gemma import (
    DiffusionGemmaTextScaledWordEmbedding,
    _first_eos_token_id,
    _packs_samples,
    _segment_ids,
    chunked_self_conditioning_embeddings,
    chunked_weighted_causal_loss,
    chunked_weighted_diffusion_loss,
    encoder_ar_targets,
    encoder_segments,
    set_batch_invariant_mode,
)
from ....graphs.generation_graph import FSM_SIGNAL_KEY
from ...module_modeling_base import PretrainedOmniModule
from .configuration import DiffusionGemmaTextEncoderConfig
from .processing import DiffusionGemmaTextEncoderPreprocessor


SIGNAL_TEXT_DONE = "text_done"
_END_OF_TURN_TOKENS = ("<turn|>", "<end_of_turn>")


class DiffusionGemmaTextEncoder(PretrainedOmniModule):
    """Scaled embedding table, optional untied LM head, chunked Eq. 13 loss, and block-diffusion FSM."""

    config_class = DiffusionGemmaTextEncoderConfig
    preprocessor_class = DiffusionGemmaTextEncoderPreprocessor
    base_model_prefix = "diffusion_gemma_text_encoder"
    # Keep embed_tokens and optional lm_head in one FSDP2 unit so `.soft_embed`
    # and `.decode` can access both weights unsharded simultaneously.
    _no_split_modules: list[str] = []
    SIGNAL_TEXT_DONE = SIGNAL_TEXT_DONE

    def _check_and_adjust_attn_implementation(self, attn_implementation, **kwargs):
        # Attention-free embedding/projection module: preserve the canonical selection.
        return attn_implementation

    def __init__(self, config: DiffusionGemmaTextEncoderConfig):
        super().__init__(config)
        self.config = config
        self.embed_tokens = DiffusionGemmaTextScaledWordEmbedding(
            config.vocab_size,
            config.hidden_size,
            padding_idx=config.pad_token_id,
            embed_scale=float(config.hidden_size) ** 0.5,
        )
        self.lm_head: nn.Linear | None = (
            None if config.tie_word_embeddings else nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        )
        self.final_logit_softcapping = config.final_logit_softcapping
        self._reset_diffusion_state()
        self.post_init()

    def _reset_diffusion_state(self) -> None:
        self._dg_phase: str = "prompt"
        self._dg_block: int = 0
        self._dg_step: int = 0
        self._dg_canvas: torch.Tensor | None = None
        self._dg_prev_prediction: torch.Tensor | None = None
        self._dg_last_prediction: torch.Tensor | None = None
        self._dg_generated: list[torch.Tensor] = []
        self._dg_generator: torch.Generator | None = None
        self._dg_sampler: EntropyBoundedSamplerConfig | None = None
        self._dg_max_blocks: int = 4
        self._dg_done: bool = False

    def reset_local_inference_state(self) -> None:
        super().reset_local_inference_state()
        self._reset_diffusion_state()

    def freeze_model(self) -> None:
        if getattr(self.config, "freeze", False):
            self.requires_grad_(False)

    @property
    def tokenizer(self) -> Any:
        return getattr(self, "_tokenizer", None)

    @tokenizer.setter
    def tokenizer(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def _head_weight(self) -> torch.Tensor:
        return self.embed_tokens.weight if self.lm_head is None else self.lm_head.weight

    def _project_softcapped(self, hidden_states: torch.Tensor) -> torch.Tensor:
        weight = self._head_weight()
        logits = F.linear(hidden_states.to(weight.dtype), weight).to(torch.float32)
        if self.final_logit_softcapping is not None:
            logits = torch.tanh(logits / self.final_logit_softcapping) * self.final_logit_softcapping
        return logits

    # ── Training endpoints ────────────────────────────────────────────────────

    def encode(
        self,
        input_ids: torch.LongTensor | None = None,
        decoder_input_ids: torch.LongTensor | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Embed encoder prompt/sequence ids (replacing image placeholders) and decoder canvas ids."""
        del kwargs
        out: dict[str, Any] = {}
        if input_ids is not None:
            image_mask = input_ids == self.config.image_token_id
            if bool(image_mask.any()):
                safe_ids = input_ids.clone()
                safe_ids[image_mask] = self.config.pad_token_id
            else:
                safe_ids = input_ids
            out["encoder_inputs_embeds"] = self.embed_tokens(safe_ids)
            out["image_mask"] = image_mask
        if decoder_input_ids is not None:
            out["decoder_inputs_embeds"] = self.embed_tokens(decoder_input_ids)
        return out

    def soft_embed(
        self,
        self_cond_hidden_states: torch.FloatTensor | None = None,
        self_conditioning_batch_invariant: bool = False,
        logit_elements_per_chunk: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Project Pass-1 decoder hidden states into chunked soft token embeddings."""
        del kwargs
        if self_cond_hidden_states is None:
            return {"self_conditioning_embeddings": None}

        chunk_kwargs: dict[str, Any] = {}
        if logit_elements_per_chunk is not None:
            chunk_kwargs["logit_elements_per_chunk"] = logit_elements_per_chunk

        keep_embed_grad = align_nemo.self_cond_embed_grad_enabled()
        build_embeddings = (
            align_nemo.nemo_aligned_self_conditioning_embeddings
            if keep_embed_grad
            else chunked_self_conditioning_embeddings
        )
        grad_ctx = contextlib.nullcontext() if keep_embed_grad else torch.no_grad()
        with grad_ctx, set_batch_invariant_mode(bool(self_conditioning_batch_invariant)):
            embeddings = build_embeddings(
                self_cond_hidden_states,
                self._head_weight(),
                self.embed_tokens.weight,
                self.embed_tokens.embed_scale,
                softcapping=self.final_logit_softcapping,
                **chunk_kwargs,
            )
        return {"self_conditioning_embeddings": embeddings}

    def _encoder_ar_term(
        self,
        encoder_hidden: torch.Tensor,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None,
        position_ids: torch.LongTensor | None,
        mm_token_type_ids: torch.LongTensor | None,
        encoder_prompt_mask: torch.Tensor | None,
        encoder_ar_row_weight: torch.Tensor | None,
        pack_samples: bool,
    ) -> torch.Tensor:
        ar_cu_seqlens = encoder_segments(position_ids)[0] if pack_samples else None
        ar_labels, ar_weights = encoder_ar_targets(
            input_ids,
            attention_mask,
            mm_token_type_ids,
            encoder_prompt_mask=encoder_prompt_mask,
            mask_prompt_ar_loss=self.config.mask_prompt_ar_loss,
            mask_other_tail_eos=self.config.mask_other_tail_eos,
            eos_token_id=_first_eos_token_id(self.config.eos_token_id),
            cu_seqlens=ar_cu_seqlens,
        )
        if encoder_ar_row_weight is not None:
            scale = encoder_ar_row_weight.to(device=ar_weights.device, dtype=ar_weights.dtype).reshape(-1)
            if ar_cu_seqlens is None:
                ar_weights = ar_weights * scale.reshape(-1, 1)
            else:
                segments = ar_cu_seqlens.numel() - 1
                if scale.numel() != segments:
                    raise ValueError(
                        f"`encoder_ar_row_weight` scales the AR term per example, and a packed row holds "
                        f"{segments} of them, but {scale.numel()} weights were passed."
                    )
                ar_weights = ar_weights * scale[_segment_ids(ar_cu_seqlens, input_ids.shape[1])]

        if get_parallel_state().sp_enabled:
            encoder_hidden, ar_labels, ar_weights = sharded_ar_slice(encoder_hidden, ar_labels, ar_weights)
        loss = chunked_weighted_causal_loss(
            encoder_hidden,
            self._head_weight(),
            ar_labels,
            ar_weights.to(encoder_hidden.device),
            softcapping=self.final_logit_softcapping,
        )
        return sum_over_shards(loss)

    def decode(
        self,
        hidden_states: torch.FloatTensor | None = None,
        encoder_hidden_states: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        loss_weight: torch.Tensor | None = None,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        mm_token_type_ids: torch.LongTensor | None = None,
        encoder_prompt_mask: torch.Tensor | None = None,
        encoder_ar_row_weight: torch.Tensor | None = None,
        pack_samples: bool = False,
        return_logits: bool = False,
        logit_elements_per_chunk: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Compute Eq. 13 dual-path chunked loss (``L_diff + L_AR``) without materializing full logits."""
        del kwargs
        if hidden_states is None:
            raise ValueError("DiffusionGemmaTextEncoder.decode requires `hidden_states`.")

        pack_samples = _packs_samples(self.config, pack_samples)
        logits = self._project_softcapped(hidden_states) if return_logits else None

        loss = diffusion_loss = encoder_ar_loss = None
        if labels is not None:
            if loss_weight is None:
                raise ValueError("`loss_weight` is required when `labels` is provided.")
            if logits is None:
                chunk_kwargs: dict[str, Any] = {}
                if logit_elements_per_chunk is not None:
                    chunk_kwargs["logit_elements_per_chunk"] = logit_elements_per_chunk
                diffusion_loss = chunked_weighted_diffusion_loss(
                    hidden_states,
                    self._head_weight(),
                    labels,
                    loss_weight,
                    softcapping=self.final_logit_softcapping,
                    **chunk_kwargs,
                )
            else:
                diffusion_loss = dllm_masked_cross_entropy(logits, labels, loss_weight, reduction="sum")

            loss = diffusion_loss
            if self.config.encoder_ar_loss and encoder_hidden_states is not None and input_ids is not None:
                encoder_ar_loss = self._encoder_ar_term(
                    encoder_hidden_states,
                    input_ids,
                    attention_mask,
                    position_ids,
                    mm_token_type_ids,
                    encoder_prompt_mask,
                    encoder_ar_row_weight,
                    pack_samples,
                )
                loss = loss + encoder_ar_loss

        return {
            "_loss": loss,
            "loss": loss,
            "diffusion_loss": diffusion_loss,
            "encoder_ar_loss": encoder_ar_loss,
            "logits": logits,
        }

    # ── Entropy-bounded block-diffusion generation FSM ────────────────────────

    def _end_of_turn_ids(self) -> list[int]:
        tokenizer = self.tokenizer
        if tokenizer is None:
            return []
        candidates: set[int] = set()
        eot = getattr(tokenizer, "eot_token_id", None)
        if eot is not None:
            candidates.add(int(eot))
        for token in _END_OF_TURN_TOKENS:
            token_id = tokenizer.convert_tokens_to_ids(token)
            if token_id is not None and token_id != tokenizer.unk_token_id:
                candidates.add(int(token_id))
        return sorted(candidates)

    def _extract_prompt_inputs(self, conversation_list: Any) -> dict[str, torch.Tensor]:
        items = conversation_list or []
        if items and not isinstance(items[0], (list, tuple)):
            items = [items]
        for sample in items:
            for item in sample:
                value = getattr(item, "value", None)
                if isinstance(value, dict) and "input_ids" in value:
                    return {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in value.items()}
        raise ValueError(
            "DiffusionGemmaTextEncoder.generate: no encoded prompt in the carrier. The module's preprocessor "
            "must run before the FSM; check that `data_type: seedomni` and `processing.py` are wired."
        )

    def _sample_fresh_canvas(self, batch_size: int = 1) -> torch.Tensor:
        return torch.randint(
            0,
            self.config.vocab_size,
            (batch_size, self.config.canvas_length),
            generator=self._dg_generator,
            device=self.device,
            dtype=torch.long,
        )

    def _finish_generation(self) -> dict[str, Any]:
        if self._dg_generated:
            tokens = torch.cat(self._dg_generated, dim=-1)[0].tolist()
        elif self._dg_last_prediction is not None:
            tokens = self._dg_last_prediction[0].tolist()
        else:
            tokens = []
        tokenizer = self.tokenizer
        text = tokenizer.decode(tokens, skip_special_tokens=True) if tokenizer is not None else ""
        self._dg_done = True
        return {
            FSM_SIGNAL_KEY: SIGNAL_TEXT_DONE,
            "generated": {"type": "text", "value": text, "meta": {"token_ids": tokens}},
            "decoder_inputs_embeds": None,
            "self_conditioning_embeddings": None,
            "commit_canvas_embeds": None,
            "dg_hidden_states": None,
            "is_prompt_prefill": False,
        }

    @torch.no_grad()
    def generate(
        self,
        conversation_list: Any = None,
        dg_hidden_states: torch.Tensor | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Drive the 3-module block-diffusion FSM (``prompt_encode`` then ``diffuse``)."""
        del kwargs
        if self._dg_done:
            return {"decoder_inputs_embeds": None, "commit_canvas_embeds": None, "is_prompt_prefill": False}

        gk = generation_kwargs or {}

        # State 1: `prompt_encode` — embed the prompt once and forward image tensors to vision/llm.
        if self._dg_phase == "prompt":
            prompt_inputs = self._extract_prompt_inputs(conversation_list)
            input_ids = prompt_inputs["input_ids"]
            if input_ids.dim() == 1:
                input_ids = input_ids.unsqueeze(0)
            if input_ids.shape[0] != 1:
                raise ValueError(
                    f"DiffusionGemmaTextEncoder.generate handles one sequence at a time, got {input_ids.shape[0]}."
                )
            enc = self.encode(input_ids=input_ids)
            self._dg_sampler = EntropyBoundedSamplerConfig(
                num_steps=int(gk.get("num_steps", 48)),
                entropy_budget=float(gk.get("entropy_budget", 0.1)),
                stop_threshold=float(gk.get("stop_threshold", 0.005)),
                temperature_max=float(gk.get("temperature_max", 0.8)),
                temperature_min=float(gk.get("temperature_min", 0.4)),
            )
            self._dg_max_blocks = int(gk.get("max_blocks", 4))
            gen = gk.get("generator")
            if isinstance(gen, torch.Generator):
                self._dg_generator = gen
            elif gk.get("seed") is not None:
                self._dg_generator = torch.Generator(device=self.device).manual_seed(int(gk["seed"]))
            self._dg_phase = "diffuse"
            out: dict[str, Any] = {
                "encoder_inputs_embeds": enc["encoder_inputs_embeds"],
                "image_mask": enc["image_mask"],
                "attention_mask": prompt_inputs.get("attention_mask"),
                "pixel_values": prompt_inputs.get("pixel_values"),
                "image_position_ids": prompt_inputs.get("image_position_ids"),
                "mm_token_type_ids": prompt_inputs.get("mm_token_type_ids"),
                "is_prompt_prefill": True,
            }
            return out

        # State 2: `diffuse` — step 0 of block 0 initializes the first uniform noise canvas.
        if self._dg_canvas is None:
            self._dg_canvas = self._sample_fresh_canvas(batch_size=1)
            self._dg_step = 0
            self._dg_prev_prediction = None
            return {
                "decoder_inputs_embeds": self.embed_tokens(self._dg_canvas),
                "self_conditioning_embeddings": None,
                "commit_canvas_embeds": None,
                "is_prompt_prefill": False,
            }

        if dg_hidden_states is None:
            raise RuntimeError(
                "DiffusionGemmaTextEncoder.generate expects `dg_hidden_states` from `diffusion_gemma_llm`."
            )

        sampler = self._dg_sampler or EntropyBoundedSamplerConfig()
        logits = self._project_softcapped(dg_hidden_states)
        prediction = logits.argmax(dim=-1)
        self._dg_last_prediction = prediction

        remaining = 1.0 - self._dg_step / sampler.num_steps
        temperature = (sampler.temperature_max - sampler.temperature_min) * remaining + sampler.temperature_min
        probabilities = (logits / temperature).softmax(dim=-1, dtype=torch.float32)
        entropies = torch.special.entr(probabilities).sum(dim=-1)

        settled = bool((entropies.mean(dim=-1) <= sampler.stop_threshold).all().item())
        block_done = (
            self._dg_step > 0
            and settled
            and self._dg_prev_prediction is not None
            and torch.equal(prediction, self._dg_prev_prediction)
        ) or (self._dg_step >= sampler.num_steps - 1)

        if not block_done:
            self._dg_prev_prediction = prediction
            self._dg_step += 1
            # Untempered soft embeddings for next step's self-conditioning.
            soft_probs = logits.softmax(dim=-1, dtype=torch.float32).to(self.embed_tokens.weight.dtype)
            soft_embeds = torch.matmul(soft_probs, self.embed_tokens.weight) * self.embed_tokens.embed_scale.to(
                self.embed_tokens.weight.dtype
            )
            sampled = torch.multinomial(
                probabilities.reshape(-1, self.config.vocab_size),
                num_samples=1,
                generator=self._dg_generator,
            ).reshape(1, self.config.canvas_length)
            accepted = acceptance_mask(entropies, sampler.entropy_budget)
            renoised = self._sample_fresh_canvas(batch_size=1)
            self._dg_canvas = torch.where(accepted, sampled, renoised)
            return {
                "decoder_inputs_embeds": self.embed_tokens(self._dg_canvas),
                "self_conditioning_embeddings": soft_embeds,
                "commit_canvas_embeds": None,
                "is_prompt_prefill": False,
            }

        # Block finished: check EOT / max_blocks.
        eos_ids = self._end_of_turn_ids()
        end = _first_end_of_turn(prediction[0], eos_ids)
        self._dg_generated.append(prediction[:, : end + 1] if end is not None else prediction)
        if end is not None or self._dg_block >= self._dg_max_blocks - 1:
            return self._finish_generation()

        # Equation (4): commit finished canvas via causal encoder and start next block.
        commit_canvas_embeds = self.embed_tokens(prediction)
        self._dg_block += 1
        self._dg_step = 0
        self._dg_prev_prediction = None
        self._dg_canvas = self._sample_fresh_canvas(batch_size=1)
        return {
            "commit_canvas_embeds": commit_canvas_embeds,
            "decoder_inputs_embeds": self.embed_tokens(self._dg_canvas),
            "self_conditioning_embeddings": None,
            "is_prompt_prefill": False,
        }

    def finalize(self, *, ctx: dict[str, Any]) -> dict[str, Any]:
        del ctx
        return self._finish_generation()


__all__ = ["DiffusionGemmaTextEncoder", "SIGNAL_TEXT_DONE"]
