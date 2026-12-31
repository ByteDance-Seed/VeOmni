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

"""Standalone DeepSeek-V4.1 DSpark / MTP OmniModule (``deepseek_v41_mtp``).

Holds the three DSpark draft stages (``model.mtp.{0,1,2}``) as an independent
node in the training graph so that:

* runs that do not train DSpark omit the node completely instead of loading and
  freezing ~14 B of weights inside ``deepseek_v41_llm``;
* ``deepseek_v41_mtp`` carries its own EP size (128 routed experts vs the
  backbone's 384), optimizer / LR, freeze policy, and FSDP2 stack.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import Shard
from transformers.modeling_layers import GradientCheckpointingLayer

from ......distributed.parallel_plan import ParallelPlan
from ......distributed.parallel_state import get_parallel_state
from ......ops import VeomniOp
from ......ops.kernels.linear import paired_linear
from ......utils.tensor_utils import unflatten
from ....mixins.base_mixin import BaseMixin
from ....mixins.metric_meter_mixin import MetricMeterMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....utils.conversation import ConversationItem
from ...base.sp_shard import split_sp_sharded_tensor
from ...module_modeling_base import PretrainedOmniModule
from ..checkpoint_tensor_converter import quantized_storage_dtype, validate_deepinfer_gemm_ops
from ..llm.modeling import (
    DeepseekV4RMSNorm,
    DeepseekV41Attention,
    DeepseekV41AttentionCache,
    DeepseekV41HyperConnection,
    DeepseekV41RotaryEmbedding,
    DeepseekV41SparseMoeBlock,
    DSparkConfidenceHead,
    DSparkMarkovHead,
    SequenceShard,
    apply_interleaved_rope,
    dispatch_linear,
    expand_to_streams,
    identity_pre_mix,
    init_deepseek_v41_module_weights,
    linear_quant_dtype,
    main_window_indices,
    make_linear,
    mhc_collapse,
    mhc_expand,
    require_fp32_pre_mix,
    resolve_module_op_impl,
    round_window_kv,
)
from ..ngram.modeling import pack_ngram_inputs
from .configuration import DeepseekV41MtpConfig


class DeepseekV41DSparkBlock(GradientCheckpointingLayer):
    """One DSpark stage: window attention over the backbone's main KV, then MoE."""

    def __init__(self, config: DeepseekV41MtpConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.config = config
        stage_id = layer_idx - config.num_hidden_layers
        self.stage_id = stage_id
        self.block_size = config.dspark_block_size
        self.noise_token_id = config.dspark_noise_token_id

        n_routed, n_activated = config.moe_config_for_layer(layer_idx)
        self.self_attn = DeepseekV41Attention(config, layer_idx)
        if self.self_attn.compress_ratio != 0:
            raise ValueError(
                f"DSpark stage {stage_id} (layer {layer_idx}) has compress_ratio "
                f"{self.self_attn.compress_ratio}; official DSparkAttention is window-only"
            )
        self.mlp = DeepseekV41SparseMoeBlock(
            config, layer_idx=layer_idx, n_routed_experts=n_routed, num_experts_per_tok=n_activated
        )
        self.mlp.gate._uniform_route_image_mask = True
        self.input_layernorm = DeepseekV4RMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        self.post_attention_layernorm = DeepseekV4RMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        if linear_quant_dtype(config) is not None:
            self.input_layernorm.fuse_fp8_quant = True
            self.post_attention_layernorm.fuse_fp8_quant = True
        self.attn_hc = DeepseekV41HyperConnection(config)
        self.ffn_hc = DeepseekV41HyperConnection(config)
        self.veomni_mhc_collapse = VeomniOp("mhc", "collapse", resolve_module_op_impl(config, "mhc_implementation"))
        self.veomni_mhc_post = self.attn_hc.veomni_mhc_post

        if stage_id == 0:
            n_targets = len(config.dspark_target_layer_ids)
            self.main_proj = make_linear(
                config.hidden_size * n_targets,
                config.hidden_size,
                bias=False,
                quant_dtype=linear_quant_dtype(config),
            )
            self.veomni_main_proj = VeomniOp(
                "linear",
                "standard",
                resolve_module_op_impl(config, "linear_implementation"),
                site=f"layers.{layer_idx}.main_proj",
            )
            self.main_norm = DeepseekV4RMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
        if stage_id == config.num_nextn_predict_layers - 1:
            self.norm = DeepseekV4RMSNorm(config.hidden_size, eps=config.rms_norm_eps, config=config)
            self.markov_head = DSparkMarkovHead(config.vocab_size, config.dspark_markov_rank)
            self.confidence_head = DSparkConfidenceHead(config.hidden_size + config.dspark_markov_rank)

    def project_main(self, draft_hiddens: list[torch.Tensor]) -> torch.Tensor:
        """``main_norm(main_proj(cat(target-layer inputs)))`` -- stage 0 only."""
        if self.stage_id != 0:
            raise RuntimeError("only the first DSpark stage owns main_proj")
        return self.main_norm(dispatch_linear(self.veomni_main_proj, self.main_proj, torch.cat(draft_hiddens, dim=-1)))

    def forward(
        self,
        hidden_streams: torch.Tensor,
        pre_mix: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        rotary_emb: DeepseekV41RotaryEmbedding | None = None,
        main: list[torch.Tensor] | torch.Tensor | None = None,
        shard: SequenceShard | None = None,
        input_ids: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
        factored_markov: bool = False,
        *,
        _infer_op: str | None = None,
        cache: DeepseekV41AttentionCache | None = None,
        seed_main: bool = True,
    ):
        """Enter a DSpark stage through ``__call__`` so FSDP2 unshard/reshard hooks wrap all weight reads."""
        if _infer_op is not None:
            if _infer_op == "project_main":
                return self.project_main(main)
            if _infer_op == "seed_window":
                self.seed_window(hidden_streams, position_ids, rotary_emb, cache)
                return hidden_streams
            if _infer_op == "draft":
                hidden_streams, pre_mix = self.forward_draft(
                    hidden_streams, pre_mix, position_ids, rotary_emb, cache, main, seed_main=seed_main
                )
                draft = self.collapse_draft(hidden_streams, pre_mix) if hasattr(self, "norm") else None
                return hidden_streams, pre_mix, draft
            if _infer_op == "markov_logits":
                logits, _ = self.markov_head(hidden_streams)
                return logits
            raise ValueError(f"Unknown DSpark inference op: {_infer_op!r}")

        require_fp32_pre_mix(pre_mix)
        main_x = self.project_main(main) if self.stage_id == 0 else main
        hidden_streams, pre_mix = self.forward_draft_packed(
            hidden_streams, pre_mix, position_ids, rotary_emb, main_x, shard, image_mask=image_mask
        )
        draft = markov_bias = None
        self._last_markov_head_weight = None
        if hasattr(self, "norm"):
            draft = self.collapse_draft(hidden_streams, pre_mix)
            if input_ids is not None:
                if factored_markov:
                    markov_bias, self._last_markov_head_weight = self.markov_head.encode(input_ids)
                else:
                    markov_bias, _ = self.markov_head(input_ids)
        return hidden_streams, pre_mix, main_x, draft, markov_bias

    def seed_window(
        self,
        main_x: torch.Tensor,
        position_ids: torch.Tensor,
        rotary_emb: DeepseekV41RotaryEmbedding,
        cache: DeepseekV41AttentionCache,
        *,
        detach: bool = True,
    ) -> None:
        """Write the backbone token's window KV, matching ``DSparkAttention`` at any start_pos."""
        attn = self.self_attn
        seq_len = main_x.shape[1]
        kv = self._window_kv(main_x, position_ids, rotary_emb)
        if seq_len == 1 and cache.window is not None:
            cache.append_window(kv)
            return
        width = min(attn.sliding_window, seq_len)
        window = kv[:, seq_len - width : seq_len]
        cache.window = window.detach() if detach else window

    def _window_kv(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        rotary_emb: DeepseekV41RotaryEmbedding,
    ) -> torch.Tensor:
        attn = self.self_attn
        cos, sin = rotary_emb(position_ids, compressed=False)
        kv = attn.kv_norm(dispatch_linear(attn.veomni_wkv, attn.wkv, hidden_states))
        kv = apply_interleaved_rope(kv, cos, sin, op=attn.veomni_rope)
        return round_window_kv(
            kv,
            training=attn.training,
            op=attn.veomni_kv_round_fp8,
        )

    def forward_draft(
        self,
        hidden_streams: torch.Tensor,
        pre_mix: torch.Tensor,
        position_ids: torch.Tensor,
        rotary_emb: DeepseekV41RotaryEmbedding,
        cache: DeepseekV41AttentionCache,
        main_x: torch.Tensor,
        *,
        seed_main: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One DSpark block on a draft block, after the window has been seeded from ``main_x``."""
        residual = hidden_streams
        attn_pre, attn_post, attn_comb, collapsed = self.attn_hc(hidden_streams, pre_mix)
        attn_out = self._draft_attention(
            self.input_layernorm(collapsed), position_ids, rotary_emb, cache, main_x, seed_main=seed_main
        )
        hidden_streams = mhc_expand(attn_out, residual, attn_post, attn_comb, op=self.veomni_mhc_post)

        residual = hidden_streams
        ffn_pre, ffn_post, ffn_comb, collapsed = self.ffn_hc(hidden_streams, attn_pre)
        mlp_out, _ = self.mlp(self.post_attention_layernorm(collapsed), image_mask=None)
        hidden_streams = mhc_expand(mlp_out, residual, ffn_post, ffn_comb, op=self.veomni_mhc_post)
        return hidden_streams, ffn_pre

    def _draft_attention(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        rotary_emb: DeepseekV41RotaryEmbedding,
        cache: DeepseekV41AttentionCache,
        main_x: torch.Tensor,
        *,
        seed_main: bool = True,
    ) -> torch.Tensor:
        """Window attention: queries from the draft tokens, KV = cached main + draft KV."""
        attn = self.self_attn
        if seed_main and main_x.shape[1] == 1:
            self.seed_window(main_x, position_ids[:, :1], rotary_emb, cache)

        batch, block_size, _ = hidden_states.shape
        can_inplace = not torch.is_grad_enabled()
        draft_positions = position_ids[:, :1] + 1 + torch.arange(block_size, device=hidden_states.device)
        cos, sin = rotary_emb(draft_positions, compressed=False)

        if can_inplace and attn.veomni_wq_a.impl == "deepinfer" and attn.veomni_wkv.impl == "deepinfer":
            wq_a_out, wkv_out = paired_linear(
                hidden_states, attn.wq_a, attn.wkv, op_a=attn.veomni_wq_a, op_b=attn.veomni_wkv
            )
        else:
            wq_a_out = dispatch_linear(attn.veomni_wq_a, attn.wq_a, hidden_states)
            wkv_out = dispatch_linear(attn.veomni_wkv, attn.wkv, hidden_states)
        q_residual = attn.q_norm(wq_a_out)
        query = dispatch_linear(attn.veomni_wq_b, attn.wq_b, q_residual).unflatten(-1, (attn.n_heads, attn.head_dim))
        query = apply_interleaved_rope(
            query, cos.unsqueeze(-2), sin.unsqueeze(-2), inplace=can_inplace, op=attn.veomni_rope
        )

        kv = attn.kv_norm(wkv_out)
        kv = apply_interleaved_rope(kv, cos, sin, inplace=can_inplace, op=attn.veomni_rope)
        kv = round_window_kv(
            kv,
            training=attn.training,
            op=attn.veomni_kv_round_fp8,
        )

        window = cache.window
        if window is None:
            raise RuntimeError("DSpark window cache is empty; seed it from the backbone token first")
        window_len = window.shape[1]
        topk_idxs = (
            torch.cat(
                [
                    torch.arange(window_len, device=hidden_states.device, dtype=torch.int32),
                    window_len + torch.arange(block_size, device=hidden_states.device, dtype=torch.int32),
                ]
            )
            .view(1, 1, -1)
            .expand(batch, block_size, -1)
        )

        sink = attn.attn_sink.float().contiguous()
        if attn.veomni_dsa_attention.impl == "deepinfer":
            output = attn.veomni_dsa_attention(
                query,
                window,
                kv,
                sink,
                draft_positions,
                sliding_window=attn.sliding_window,
                compress_ratio=0,
                sm_scale=attn.softmax_scale,
                topk_idxs=topk_idxs,
            )
        else:
            output = attn.veomni_dsa_attention(
                query.contiguous(),
                torch.cat([window, kv], dim=1).contiguous(),
                None,
                sink,
                draft_positions,
                sliding_window=attn.sliding_window,
                compress_ratio=0,
                sm_scale=attn.softmax_scale,
                topk_idxs=topk_idxs.contiguous(),
            )
        output = apply_interleaved_rope(
            output, cos.unsqueeze(-2), sin.unsqueeze(-2), inplace=can_inplace, conjugate=True, op=attn.veomni_rope
        )
        grouped = dispatch_linear(attn.veomni_wo_a, attn.wo_a, output.reshape(batch, block_size, attn.n_groups, -1))
        return dispatch_linear(attn.veomni_wo_b, attn.wo_b, grouped.flatten(2))

    def forward_draft_packed(
        self,
        hidden_streams: torch.Tensor,
        pre_mix: torch.Tensor,
        position_ids: torch.Tensor,
        rotary_emb: DeepseekV41RotaryEmbedding,
        main_x: torch.Tensor,
        shard: SequenceShard | None = None,
        image_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        residual = hidden_streams
        attn_pre, attn_post, attn_comb, collapsed = self.attn_hc(hidden_streams, pre_mix)
        attn_out = self._packed_draft_attention(
            self.input_layernorm(collapsed), position_ids, rotary_emb, main_x, shard
        )
        hidden_streams = mhc_expand(attn_out, residual, attn_post, attn_comb, op=self.veomni_mhc_post)

        residual = hidden_streams
        ffn_pre, ffn_post, ffn_comb, collapsed = self.ffn_hc(hidden_streams, attn_pre)
        mlp_out, _ = self.mlp(self.post_attention_layernorm(collapsed), image_mask=image_mask)
        hidden_streams = mhc_expand(mlp_out, residual, ffn_post, ffn_comb, op=self.veomni_mhc_post)
        return hidden_streams, ffn_pre

    def _packed_draft_attention(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        rotary_emb: DeepseekV41RotaryEmbedding,
        main_x: torch.Tensor,
        shard: SequenceShard | None = None,
    ) -> torch.Tensor:
        if main_x.shape[:2] != hidden_states.shape[:2]:
            raise ValueError(
                f"packed DSpark expected main_x shape {tuple(hidden_states.shape[:2])}, got {tuple(main_x.shape[:2])}"
            )
        attn = self.self_attn
        batch, seq_len, _ = hidden_states.shape
        cos, sin = rotary_emb(position_ids, compressed=False)

        q_residual = attn.q_norm(dispatch_linear(attn.veomni_wq_a, attn.wq_a, hidden_states))
        query = dispatch_linear(attn.veomni_wq_b, attn.wq_b, q_residual).unflatten(-1, (attn.n_heads, attn.head_dim))
        query = apply_interleaved_rope(query, cos.unsqueeze(-2), sin.unsqueeze(-2), op=attn.veomni_rope)

        kv = self._window_kv(hidden_states, position_ids, rotary_emb)
        main_kv = self._window_kv(main_x, position_ids, rotary_emb)
        if shard is None:
            main_idxs = self._main_window_indices(position_ids)
        else:
            main_kv = shard.gather_kv(main_kv)
            main_idxs = shard.local_rows(self._main_window_indices(shard.position_ids))
        pool = torch.cat([main_kv, kv], dim=1)
        own_idxs = main_kv.shape[1] + torch.arange(seq_len, device=hidden_states.device, dtype=torch.int32)
        topk_idxs = torch.cat([main_idxs, own_idxs.view(1, -1, 1).expand(batch, -1, -1)], dim=-1)

        output = attn.veomni_dsa_attention(
            query.contiguous(),
            pool.contiguous(),
            None,
            attn.attn_sink.float().contiguous(),
            position_ids,
            sliding_window=attn.sliding_window,
            compress_ratio=attn.compress_ratio,
            sm_scale=attn.softmax_scale,
            topk_idxs=topk_idxs.contiguous(),
        )
        output = apply_interleaved_rope(output, cos.unsqueeze(-2), -sin.unsqueeze(-2), op=attn.veomni_rope)
        grouped = dispatch_linear(attn.veomni_wo_a, attn.wo_a, output.reshape(batch, seq_len, attn.n_groups, -1))
        return dispatch_linear(attn.veomni_wo_b, attn.wo_b, grouped.flatten(2))

    def _main_window_indices(self, position_ids: torch.Tensor) -> torch.Tensor:
        return main_window_indices(position_ids, self.self_attn.sliding_window)

    def collapse_draft(self, hidden_streams: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
        if not hasattr(self, "norm"):
            raise RuntimeError("only the last DSpark stage owns the draft norm")
        return self.norm(mhc_collapse(hidden_streams, pre_mix, op=self.veomni_mhc_collapse))


def build_dspark_blocks(config: DeepseekV41MtpConfig) -> nn.ModuleList:
    """``num_nextn_predict_layers`` stages, or empty when the config has none."""
    n_stages = config.num_nextn_predict_layers
    if n_stages <= 0 or config.dspark_block_size <= 0:
        return nn.ModuleList()
    return nn.ModuleList(DeepseekV41DSparkBlock(config, config.num_hidden_layers + stage) for stage in range(n_stages))


class DeepseekV41MtpBackbone(nn.Module):
    """The DSpark stage stack (``model.mtp.*``) plus its rotary frequency buffer."""

    def __init__(self, config: DeepseekV41MtpConfig) -> None:
        super().__init__()
        validate_deepinfer_gemm_ops(config)
        self.config = config
        self.mtp = build_dspark_blocks(config)
        self.rotary_emb = DeepseekV41RotaryEmbedding(config)

    def project_main(self, draft_hiddens: list[torch.Tensor]) -> torch.Tensor:
        if not self.mtp:
            raise RuntimeError("project_main was called but this module has no DSpark stages")
        return self.mtp[0](draft_hiddens[0], main=draft_hiddens, _infer_op="project_main")

    def seed_windows(
        self,
        draft_hiddens: list[torch.Tensor],
        position_ids: torch.Tensor,
        caches: list[DeepseekV41AttentionCache],
    ) -> torch.Tensor | None:
        """Write each DSpark stage's window KV from the backbone's target-layer inputs."""
        if not self.mtp:
            return None
        if len(draft_hiddens) != len(self.config.dspark_target_layer_ids):
            raise ValueError(
                f"DSpark expected {len(self.config.dspark_target_layer_ids)} target-layer hiddens, "
                f"got {len(draft_hiddens)}"
            )
        if len(caches) != len(self.mtp):
            raise ValueError(f"DSpark cache has {len(caches)} slots but there are {len(self.mtp)} stages")
        main_x = self.project_main(draft_hiddens)
        for stage, cache in zip(self.mtp, caches):
            stage(main_x, position_ids=position_ids, rotary_emb=self.rotary_emb, _infer_op="seed_window", cache=cache)
        return main_x

    def forward_train(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        draft_hiddens: list[torch.Tensor],
        shard: SequenceShard | None = None,
        input_ids: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
        factored_markov: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Teacher-forced DSpark on the packed row."""
        if not self.mtp:
            raise RuntimeError("forward_train was called but this module has no DSpark stages")
        if len(draft_hiddens) != len(self.config.dspark_target_layer_ids):
            raise ValueError(
                f"DSpark expected {len(self.config.dspark_target_layer_ids)} target-layer hiddens, "
                f"got {len(draft_hiddens)}"
            )
        hidden_streams = expand_to_streams(inputs_embeds, self.config.hc_mult)
        pre_mix = identity_pre_mix(hidden_streams, self.config.hc_mult)
        if input_ids is not None and shard is not None:
            input_ids = shard.local_rows(F.pad(input_ids, (0, shard.full_len - input_ids.shape[1])))
        main: Any = draft_hiddens
        draft = markov_bias = None
        last = len(self.mtp) - 1
        for stage_id, stage in enumerate(self.mtp):
            hidden_streams, pre_mix, main, draft, markov_bias = stage(
                hidden_streams,
                pre_mix,
                position_ids,
                self.rotary_emb,
                main,
                shard,
                input_ids if stage_id == last else None,
                image_mask,
                factored_markov if stage_id == last else False,
            )
        return draft, markov_bias

    def forward_spec(
        self,
        draft_embeds: torch.Tensor,
        position: int,
        caches: list[DeepseekV41AttentionCache],
        main_x: torch.Tensor,
        *,
        seed_main: bool = True,
    ) -> torch.Tensor:
        """One DSpark block after a verified token, matching official ``forward_spec``."""
        if not self.mtp:
            raise RuntimeError("forward_spec was called but this module has no DSpark stages")
        if draft_embeds.dim() == 2:
            draft_embeds = draft_embeds.unsqueeze(0)
        if main_x.dim() == 2:
            main_x = main_x.unsqueeze(0)
        batch = draft_embeds.shape[0]
        position_ids = torch.full((batch, 1), position, dtype=torch.long, device=draft_embeds.device)
        hidden_streams = expand_to_streams(draft_embeds, self.config.hc_mult)
        pre_mix = identity_pre_mix(hidden_streams, self.config.hc_mult)
        draft: torch.Tensor | None = None
        for stage, cache in zip(self.mtp, caches):
            hidden_streams, pre_mix, draft = stage(
                hidden_streams,
                pre_mix,
                position_ids,
                self.rotary_emb,
                main_x,
                _infer_op="draft",
                cache=cache,
                seed_main=seed_main,
            )
        if draft is None:
            raise RuntimeError("the last DSpark stage must own the draft norm")
        return draft


class TrainingMixin(TrainingModuleMixin):
    """Zero-copy consumer of ``dspark_inputs`` emitted by ``deepseek_v41_llm``."""

    config: DeepseekV41MtpConfig
    device: torch.device
    training: bool

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: list[list[ConversationItem]] | None = None
        self._pack_inputs_embeds_shape: torch.Tensor | None = None
        self._sequence_shard: Any = None

    @pre_forward("forward")
    def forward_pre(
        self,
        conversation_list: list[list[ConversationItem]] | None = None,
        dspark_inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        self._conversation_carrier = conversation_list
        if not self.dspark_trains:
            self._pack_inputs_embeds_shape = None
            self._sequence_shard = None
            # PyTorch FSDP2's ``_root_pre_forward`` calls ``_to_kwargs(args, kwargs, ...)``
            # on CUDA and indexes ``args_tuple[0]``, which raises ``IndexError`` when both
            # ``args`` and ``kwargs`` are empty. Match ``vision``'s non-empty sentinel.
            return {"draft_hiddens": None}
        if not dspark_inputs:
            raise ValueError(
                "deepseek_v41_mtp is trainable in the graph but deepseek_v41_llm did not emit "
                "`dspark_inputs`. Set `emit_draft_hiddens: true` on `deepseek_v41_llm` "
                "(with non-empty `dspark_target_layer_ids` and `dspark_block_size > 0`)."
            )

        self._pack_inputs_embeds_shape = dspark_inputs["pack_shape"]
        self._sequence_shard = dspark_inputs["sequence_shard"]
        sample_seqlens = dspark_inputs.get("sample_seqlens")
        if sample_seqlens:
            self.metric_meter_set_seqlens("forward", sample_seqlens)

        # Image rows never carry a DSpark label, so the id they pack to is arbitrary.
        dspark_input_ids, _, _ = pack_ngram_inputs(conversation_list, self.device, pad_token_id=0)
        return {
            "inputs_embeds": dspark_inputs["inputs_embeds"],
            "position_ids": dspark_inputs["position_ids"],
            "draft_hiddens": dspark_inputs["draft_hiddens"],
            "image_mask": dspark_inputs["image_mask"],
            "sequence_shard": dspark_inputs["sequence_shard"],
            "dspark_input_ids": dspark_input_ids,
            "factored_markov": True,
        }

    @post_forward("forward")
    def forward_post(self, **outputs: Any) -> dict[str, Any]:
        conversation = self._conversation_carrier
        pack_shape = self._pack_inputs_embeds_shape
        shard = self._sequence_shard
        self._conversation_carrier = None
        self._pack_inputs_embeds_shape = None
        self._sequence_shard = None

        dspark_head_weight = outputs.get("dspark_markov_head_weight")
        dspark_rows = {
            meta_key: outputs[key]
            for key, meta_key in (
                ("dspark_hidden_states", "dspark_hidden"),
                ("dspark_markov_bias", "dspark_markov_bias"),
            )
            if outputs.get(key) is not None
        }
        if dspark_rows and pack_shape is not None and conversation is not None:
            ps = get_parallel_state()
            if shard is not None and not ps.skip_sp_gather_between_modules:
                dspark_rows = {
                    key: shard.gather(rows).narrow(1, 0, shard.valid_len) for key, rows in dspark_rows.items()
                }
            use_sharded_scatter = shard is not None and ps.skip_sp_gather_between_modules
            lengths = pack_shape.prod(-1).tolist()
            first_non_dummy = None
            for meta_key, rows in dspark_rows.items():
                if rows.dim() == 3 and rows.size(0) == 1:
                    rows = rows.squeeze(0)
                row_chunks = (
                    split_sp_sharded_tensor(rows, lengths, ps.sp_rank, ps.sp_size)
                    if use_sharded_scatter
                    else unflatten(rows, pack_shape)
                )
                row_iter = iter(row_chunks)
                for sample in conversation:
                    for part in sample:
                        if part.is_dummy:
                            continue
                        if first_non_dummy is None:
                            first_non_dummy = part
                        part.meta[meta_key] = next(row_iter)
                if next(row_iter, None) is not None:
                    raise RuntimeError(f"{meta_key} segment count exceeds non-dummy conversation items.")
            if first_non_dummy is not None:
                if dspark_head_weight is not None:
                    first_non_dummy.meta["dspark_markov_head_weight"] = dspark_head_weight
                if self.config.detach_backbone:
                    first_non_dummy.meta["dspark_detach_lm_head"] = True

        # Clear ``dspark_inputs`` on the shared batch so references to
        # ``draft_hiddens`` / ``inputs_embeds`` are released before decode.
        return {"conversation_list": conversation, "dspark_inputs": None}


class MeterMixin(MetricMeterMixin):
    """Per-module training FLOPs meter for the DSpark stages."""

    config: DeepseekV41MtpConfig

    def estimate_flops(self, seqlens: list[int]) -> float:
        config = self.config
        n_stages = config.num_nextn_predict_layers if config.dspark_block_size > 0 else 0
        if n_stages <= 0:
            return 0.0
        hidden = config.hidden_size
        heads = config.num_attention_heads
        head_dim = config.head_dim
        n_routed = config.dspark_n_routed_experts or config.n_routed_experts
        n_activated = config.dspark_num_experts_per_tok or config.num_experts_per_tok

        attn_linear = (
            hidden * config.q_lora_rank
            + config.q_lora_rank * heads * head_dim
            + hidden * head_dim
            + heads * head_dim * config.o_lora_rank
            + config.o_groups * config.o_lora_rank * hidden
        )
        moe = (
            n_activated * 3 * hidden * config.moe_intermediate_size
            + config.n_shared_experts * 3 * hidden * config.moe_intermediate_size
            + hidden * n_routed
        )
        mhc = 2 * (2 + config.hc_mult) * config.hc_mult * config.hc_mult * hidden
        main_proj = len(config.dspark_target_layer_ids) * hidden * hidden
        per_token = (attn_linear + moe + mhc) * n_stages + main_proj

        tokens = sum(seqlens)
        dense_flops = 6 * per_token * tokens
        # DSpark attention is window-only (no compressed KV / indexer).
        attn_flops = 12 * tokens * config.sliding_window * head_dim * heads * n_stages
        return (dense_flops + attn_flops) / 1e12

    def get_parallel_plan(self) -> ParallelPlan:
        ep_plan = {
            "model.mtp.*.mlp.experts.gate_up_proj": Shard(0),
            "model.mtp.*.mlp.experts.down_proj": Shard(0),
        }
        if quantized_storage_dtype(self.config) is not None:
            ep_plan["model.mtp.*.mlp.experts.gate_up_proj_scale"] = Shard(0)
            ep_plan["model.mtp.*.mlp.experts.down_proj_scale"] = Shard(0)
        return ParallelPlan(extra_parallel_plan={"ep": ep_plan})


class DeepseekV41Mtp(TrainingMixin, MeterMixin, BaseMixin, PretrainedOmniModule):
    """``deepseek_v41_mtp`` -- the DSpark draft stages as a standalone OmniModule."""

    config_class = DeepseekV41MtpConfig
    supports_sp_sharded_handoff = True
    base_model_prefix = "deepseek_v41_mtp"
    main_input_name = "inputs_embeds"
    _no_split_modules = ["DeepseekV41DSparkBlock"]
    supports_gradient_checkpointing = True

    def _check_and_adjust_attn_implementation(self, attn_implementation, **kwargs):
        return attn_implementation

    @staticmethod
    def _create_checkpoint_tensor_converter(model: DeepseekV41Mtp):
        from ..checkpoint_tensor_converter import create_deepseek_v41_mtp_checkpoint_tensor_converter

        return create_deepseek_v41_mtp_checkpoint_tensor_converter(model)

    def __init__(self, config: DeepseekV41MtpConfig) -> None:
        validate_deepinfer_gemm_ops(config)
        super().__init__(config)
        self.config = config
        self.model = DeepseekV41MtpBackbone(config)
        self._dspark_caches: list[DeepseekV41AttentionCache] | None = None
        self._dspark_main: torch.Tensor | None = None
        self._dspark_ready: bool = False
        self._dspark_last_seeded_pos: int = -1
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        if getattr(module, "is_quantized", False):
            return
        super()._init_weights(module)
        init_deepseek_v41_module_weights(module, self.config.initializer_range)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None, **kwargs) -> None:
        checkpoint_kwargs = dict(gradient_checkpointing_kwargs or {})
        if checkpoint_kwargs.get("use_reentrant"):
            raise ValueError(
                "deepseek_v41_mtp does not support reentrant gradient checkpointing because draft stages "
                "capture side outputs (factored Markov head weights) inside forward. "
                "Set model.accelerator.gradient_checkpointing.enable_reentrant=False."
            )
        checkpoint_kwargs["use_reentrant"] = False
        super().gradient_checkpointing_enable(gradient_checkpointing_kwargs=checkpoint_kwargs, **kwargs)

    def freeze_model(self) -> None:
        if self.config.freeze:
            self.model.mtp.requires_grad_(False)

    @property
    def dspark_trains(self) -> bool:
        return self.training and bool(self.model.mtp) and any(p.requires_grad for p in self.model.mtp.parameters())

    def forward(  # type: ignore[override]
        self,
        inputs_embeds: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        draft_hiddens: list[torch.Tensor] | None = None,
        image_mask: torch.Tensor | None = None,
        sequence_shard: SequenceShard | None = None,
        dspark_input_ids: torch.Tensor | None = None,
        factored_markov: bool = False,
        dspark_caches: list[DeepseekV41AttentionCache] | None = None,
        dspark_main: torch.Tensor | None = None,
        dspark_start_pos: int | None = None,
        seed_main: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        if dspark_caches is not None:
            if inputs_embeds is None:
                raise ValueError("deepseek_v41_mtp speculative forward requires inputs_embeds.")
            if dspark_main is None:
                raise ValueError("deepseek_v41_mtp speculative forward requires dspark_main.")
            if dspark_start_pos is None:
                if position_ids is None:
                    raise ValueError("deepseek_v41_mtp speculative forward requires dspark_start_pos or position_ids.")
                start_pos = int(position_ids.reshape(-1)[0].item())
            else:
                start_pos = int(dspark_start_pos)
            out = self.model.forward_spec(
                inputs_embeds,
                start_pos,
                dspark_caches,
                dspark_main,
                seed_main=seed_main,
            )
            return {"dspark_hidden_states": out}
        if not self.dspark_trains or not draft_hiddens:
            return {}
        if inputs_embeds is None:
            raise ValueError("deepseek_v41_mtp requires inputs_embeds from deepseek_v41_llm.")
        if position_ids is None:
            raise ValueError("deepseek_v41_mtp requires position_ids from deepseek_v41_llm.")
        if self.config.detach_backbone:
            inputs_embeds = inputs_embeds.detach()
            draft_hiddens = [h.detach() for h in draft_hiddens]
        draft, markov_bias = self.model.forward_train(
            inputs_embeds,
            position_ids,
            draft_hiddens,
            sequence_shard,
            dspark_input_ids,
            image_mask=image_mask,
            factored_markov=factored_markov,
        )
        outputs: dict[str, Any] = {"dspark_hidden_states": draft}
        if markov_bias is not None:
            outputs["dspark_markov_bias"] = markov_bias
            markov_hw = getattr(self.model.mtp[-1], "_last_markov_head_weight", None)
            if markov_hw is not None:
                outputs["dspark_markov_head_weight"] = markov_hw
        return outputs

    def reset_local_inference_state(self) -> None:
        return

    def reset_global_inference_state(self) -> None:
        self.reset_local_inference_state()
        self._dspark_caches = None
        self._dspark_main = None
        self._dspark_ready = False
        self._dspark_last_seeded_pos = -1

    def generate(
        self,
        conversation_list: list[ConversationItem] | None = None,
        dspark_prefill_hiddens: list[torch.Tensor] | None = None,
        dspark_prefill_positions: torch.Tensor | None = None,
        dspark_step: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        if getattr(self, "_dspark_caches", None) is None:
            return self._prefill(conversation_list, dspark_prefill_hiddens, dspark_prefill_positions)
        return self._step(conversation_list, dspark_step)

    def _prefill(
        self,
        conversation_list: list[ConversationItem],
        dspark_prefill_hiddens: list[torch.Tensor] | None,
        dspark_prefill_positions: torch.Tensor | None,
    ) -> dict[str, Any]:
        """Seed each DSpark stage's window cache from the backbone's prefill target-layer inputs."""
        self._dspark_caches = [
            DeepseekV41AttentionCache(compress_ratio=0, sliding_window=self.config.sliding_window)
            for _ in range(len(self.model.mtp))
        ]
        self._dspark_main = None
        self._dspark_last_seeded_pos = -1
        if dspark_prefill_hiddens and self._dspark_caches and dspark_prefill_positions is not None:
            self.model.seed_windows(
                dspark_prefill_hiddens,
                dspark_prefill_positions,
                self._dspark_caches,
            )
            self._dspark_main = self.model.project_main([h[:, -1:] for h in dspark_prefill_hiddens]).detach()
            if dspark_prefill_positions.numel() > 0:
                self._dspark_last_seeded_pos = int(dspark_prefill_positions.reshape(-1)[-1].item())
        self._dspark_ready = False
        return {
            "conversation_list": conversation_list,
            "dspark_prefill_hiddens": None,
            "dspark_prefill_positions": None,
        }

    def _step(
        self,
        conversation_list: list[ConversationItem],
        dspark_step: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Update DSpark window caches and draft the next speculative block."""
        if dspark_step is None:
            return {
                "conversation_list": conversation_list,
                "dspark_step": None,
                "dspark_hiddens": None,
                "dspark_start_id": None,
                "dspark_markov_logits": None,
                "dspark_accepted_ids": None,
            }

        draft_hiddens = dspark_step.get("draft_hiddens")
        position = int(dspark_step["position"])
        accepted = int(dspark_step["accepted"])
        verified_block = bool(dspark_step["verified_block"])
        dspark_start_id = dspark_step.get("dspark_start_id")
        dspark_accepted_ids = dspark_step.get("dspark_accepted_ids")
        tail = conversation_list[-1]

        spec_hiddens: torch.Tensor | None = None
        if self.model.mtp:
            main_accepted = (
                self.model.project_main([h[:, :accepted] for h in draft_hiddens]).detach() if draft_hiddens else None
            )
            if verified_block and accepted > 1 and main_accepted is not None:
                if self._dspark_main is not None and position - 1 > self._dspark_last_seeded_pos:
                    prev_pos = torch.full(
                        (self._dspark_main.shape[0], 1),
                        position - 1,
                        device=self._dspark_main.device,
                        dtype=torch.long,
                    )
                    for stage, dspark_cache in zip(self.model.mtp, self._dspark_caches):
                        stage(
                            self._dspark_main,
                            position_ids=prev_pos,
                            rotary_emb=self.model.rotary_emb,
                            _infer_op="seed_window",
                            cache=dspark_cache,
                        )
                    self._dspark_last_seeded_pos = position - 1
                if accepted > 2:
                    pos_prefix = (
                        position + torch.arange(accepted - 2, device=main_accepted.device, dtype=torch.long)
                    ).unsqueeze(0)
                    for stage, dspark_cache in zip(self.model.mtp, self._dspark_caches):
                        for idx in range(accepted - 2):
                            stage(
                                main_accepted[:, idx : idx + 1],
                                position_ids=pos_prefix[:, idx : idx + 1],
                                rotary_emb=self.model.rotary_emb,
                                _infer_op="seed_window",
                                cache=dspark_cache,
                            )
                    self._dspark_last_seeded_pos = position + accepted - 3
                self._dspark_main = main_accepted[:, accepted - 2 : accepted - 1]
                self._dspark_ready = True

            # Both single-token and verified-block steps keep the same invariant:
            # ``tail.meta["dspark_embeds"][0]`` holds the last verified token at
            # ``last_pos = position + accepted - 1``, so ``_run_spec`` seeds main KV
            # up to ``last_pos - 1`` and assigns rotary positions starting at ``last_pos``.
            spec_hiddens = self._run_spec(tail, start_pos=position + accepted - 2)
            if main_accepted is not None:
                self._dspark_main = main_accepted[:, accepted - 1 : accepted]
            self._dspark_ready = True

        return {
            "conversation_list": conversation_list,
            "dspark_step": None,
            "dspark_hiddens": spec_hiddens,
            "dspark_start_id": None if spec_hiddens is None else dspark_start_id,
            "dspark_markov_logits": None if spec_hiddens is None else self._markov_logits,
            "dspark_accepted_ids": dspark_accepted_ids,
        }

    def _markov_logits(self, token_id: int) -> torch.Tensor:
        """Compute Markov residual logits through the owning ``DeepseekV41DSparkBlock`` FSDP2 unit."""
        token = torch.tensor([token_id], dtype=torch.long, device=self.device)
        return self.model.mtp[-1](token, _infer_op="markov_logits")

    def _run_spec(self, tail: ConversationItem, *, start_pos: int) -> torch.Tensor | None:
        if (
            not self.model.mtp
            or not self._dspark_caches
            or not self._dspark_ready
            or self._dspark_main is None
            or tail.meta.get("dspark_embeds") is None
        ):
            return None
        embeds = tail.meta["dspark_embeds"]
        if not torch.is_tensor(embeds):
            return None
        embeds_dev = embeds.to(self.device)
        should_seed = start_pos > self._dspark_last_seeded_pos
        out = self.forward(
            inputs_embeds=embeds_dev,
            dspark_caches=self._dspark_caches,
            dspark_main=self._dspark_main,
            dspark_start_pos=start_pos,
            seed_main=should_seed,
        )["dspark_hidden_states"]
        if should_seed:
            self._dspark_last_seeded_pos = start_pos
        return out


__all__ = [
    "DSparkConfidenceHead",
    "DSparkMarkovHead",
    "DeepseekV41DSparkBlock",
    "DeepseekV41Mtp",
    "DeepseekV41MtpBackbone",
    "build_dspark_blocks",
]
