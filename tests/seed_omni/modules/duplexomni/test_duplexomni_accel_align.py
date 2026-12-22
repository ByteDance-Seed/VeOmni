"""Phase 3 numerical & distributed alignment tests for DuplexOmni in SeedOmni.

1. **Upstream Reference Alignment** (``test_duplexomni_matches_upstream_reference_logits_and_losses``):
   Compares VeOmni's SeedOmni ``DuplexOmni`` composed graph (``duplexomni_text_encoder``
   -> ``duplexomni_llm`` -> ``duplexomni_talker`` + ``duplexomni_codec``) against a
   standalone line-for-line reference implementation of upstream
   ``MuyeHuang/DuplexOmni`` (``Qwen3OmniE2EModel`` in
   ``swift/megatron/model/mm_gpt/qwen3_omni_e2e.py``) on identical Toy weights and
   a real-format multi-slice (480 ms TDM) sample with ``[CUT]`` ghost-text masking.
   Verifies:
   - Thinker logits & Thinker CE Loss
   - Talker AR logits & Talker AR Loss
   - MTP residual logits (all ``G - 1`` groups) & MTP Loss
   - Joint Total Loss & all Thinker / Talker parameter gradients.

2. **Distributed Parity — FSDP2 / Ulysses SP / MoE EP** (CPU gloo + CUDA NCCL):
   Verifies that VeOmni's composed DuplexOmni graph under:
   - FSDP2 (``dp=2, sp=1``)
   - FSDP2 + Ulysses SP (``dp=1, sp=2``)
   - FSDP2 + Talker MoE Expert Parallelism (``ep=2`` via ``DuplexOmniTalker.get_parallel_plan()``)
   matches single-device Eager reference on loss and every parameter gradient.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeTalkerConfig,
    Qwen3OmniMoeThinkerConfig,
)
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeTalkerForConditionalGeneration,
)

from scripts.ci.accelerator.launch_plan import LaunchSpec, runner_device_count
from tests.tools.training_utils import make_eager_ops_config
from veomni.data.seed_omni.utils.duplex_time_slice import (
    DUPLEX_PRECOMPUTED_CODEC_KEY,
    encode_codec_payload,
)
from veomni.distributed.parallel_state import _init_parallel_state, clear_parallel_state, use_parallel_state
from veomni.models.configuration_base import get_veomni_config_class
from veomni.models.seed_omni import OMNI_CONFIG_REGISTRY, OMNI_MODEL_REGISTRY
from veomni.models.seed_omni.configuration_omni import OmniConfig
from veomni.models.seed_omni.modeling_omni import OmniModel
from veomni.models.seed_omni.modules.duplexomni.carrier import (
    DUPLEX_ENCODED_FLAG,
)
from veomni.models.seed_omni.modules.duplexomni.hf_layout import DUPLEXOMNI_HF_LAYOUT
from veomni.models.seed_omni.modules.duplexomni.text_encoder.chat_template import DuplexOmniChatTemplate
from veomni.models.seed_omni.utils.conversation import _OMNI_TOKEN_LEN, ConversationItem
from veomni.models.seed_omni.utils.executor import TrainNodeRunner
from veomni.models.transformers.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeThinkerForConditionalGeneration,
)
from veomni.utils.device import (
    IS_CUDA_AVAILABLE,
    IS_NPU_AVAILABLE,
    get_device_type,
    get_dist_comm_backend,
    get_torch_device,
)


_CI_CPU_1 = LaunchSpec(device="cpu")
_CI_CPU_2 = LaunchSpec(nproc=2, device="cpu")
_CI_ACCELERATOR_2 = LaunchSpec(nproc=2, device="accelerator")

_JOINT_EDGES = [
    {"from": "duplexomni_text_encoder.encode", "to": "duplexomni_llm"},
    {"from": "duplexomni_llm", "to": "duplexomni_text_encoder.decode"},
    {"from": "duplexomni_llm", "to": "duplexomni_talker"},
    {"from": "duplexomni_codec.encode", "to": "duplexomni_talker"},
    {"from": "duplexomni_text_encoder.decode", "to": "end"},
    {"from": "duplexomni_talker", "to": "end"},
]


class _AlignFakeTokenizer:
    eos_token_id = 1
    _MARKERS = {
        "<|im_end|>": 1,
        "<|im_start|>": 2,
        "system": 3,
        "user": 4,
        "assistant": 5,
        "<|audio_start|>": 6,
        "<|audio_end|>": 7,
        "<|audio_pad|>": 8,
        "<|image_pad|>": 9,
        "<|video_pad|>": 10,
        "<tts_text_bos>": 11,
        "<tts_text_eod>": 12,
        "<tts_pad>": 13,
    }

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._MARKERS.get(token, 0)

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        del add_special_tokens
        return {"input_ids": [14 + (ord(c) % 40) for c in text]}

    def decode(self, ids: Any) -> str:
        del ids
        return ""

    def __len__(self) -> int:
        return 64


def _toy_thinker_and_talker_dicts() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    thinker_dict = {
        "model_type": "qwen3_omni_moe_thinker",
        "audio_token_id": 8,
        "position_id_per_seconds": 13,
        "audio_config": {
            "d_model": 32,
            "downsample_hidden_size": 16,
            "encoder_attention_heads": 2,
            "encoder_ffn_dim": 64,
            "encoder_layers": 1,
            "num_hidden_layers": 1,
            "num_mel_bins": 16,
            "output_dim": 32,
            "n_window": 50,
            "n_window_infer": 800,
            "max_source_positions": 100,
            "conv_chunksize": 50,
        },
        "vision_config": {
            "depth": 1,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "out_hidden_size": 32,
            "patch_size": 4,
            "spatial_patch_size": 4,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "deepstack_visual_indexes": [0],
        },
        "text_config": {
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "moe_intermediate_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "max_position_embeddings": 256,
            "tie_word_embeddings": False,
            "output_router_logits": False,
            "router_aux_loss_coef": 0.0,
            "rope_scaling": {
                "type": "default",
                "rope_type": "default",
                "mrope_section": [2, 1, 1],
                "mrope_interleaved": True,
                "interleaved": True,
            },
        },
    }
    talker_dict = {
        "accept_hidden_layer": 1,
        "thinker_hidden_size": 32,
        "num_code_groups": 4,
        "codec_bos_id": 60,
        "codec_eos_token_id": 61,
        "codec_pad_id": 59,
        "codec_nothink_id": 56,
        "codec_think_bos_id": 57,
        "codec_think_eos_id": 58,
        "speaker_id": {"default": 55},
        "spatial_merge_size": 2,
        "position_id_per_seconds": 13,
        "text_config": {
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "moe_intermediate_size": 16,
            "shared_expert_intermediate_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "max_position_embeddings": 256,
            "rope_scaling": {
                "type": "default",
                "rope_type": "default",
                "mrope_section": [2, 1, 1],
                "interleaved": True,
            },
        },
        "code_predictor_config": {
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "num_code_groups": 4,
            "layer_types": ["full_attention"],
        },
    }
    code2wav_dict = {
        "codebook_dim": 16,
        "codebook_size": 64,
        "semantic_codebook_size": 64,
        "decoder_dim": 32,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "num_hidden_layers": 1,
        "num_quantizers": 4,
        "num_semantic_quantizers": 1,
        "upsample_rates": [2, 2],
        "upsampling_ratios": [2],
        "vector_quantization_hidden_dimension": 16,
        "sliding_window": 16,
        "max_position_embeddings": 128,
    }
    return thinker_dict, talker_dict, code2wav_dict


def _make_duplex_sample(
    *,
    seed: int = 101,
    num_slices: int = 3,
    frames_per_slice: int = 6,
    include_cut_slice: bool = True,
) -> tuple[list[ConversationItem], dict[str, Any]]:
    """Build a multi-slice DuplexOmni sample (pre-tokenized via DuplexOmniChatTemplate) plus raw upstream tensors."""
    gen = torch.Generator().manual_seed(seed)
    # Build items representing: system + N (user, assistant) 480 ms TDM slices.
    # For `include_cut_slice`, the final slice has `loss_mask=0` (ghost text under `[CUT]`),
    # exercising DuplexOmni's per-slice loss_mask rule while still conditioning the Talker.
    im_start, im_end = 2, 1
    sys_id, usr_id, asst_id = 3, 4, 5
    items: list[ConversationItem] = []

    sys_ids = torch.tensor([im_start, sys_id, 14, 15, im_end], dtype=torch.long)
    items.append(
        ConversationItem(
            type="text",
            value=sys_ids,
            role="system",
            meta={
                "labels": torch.full_like(sys_ids, -100),
                "attention_mask": torch.ones_like(sys_ids),
                _OMNI_TOKEN_LEN: int(sys_ids.numel()),
            },
        )
    )

    assistant_spans: list[tuple[int, int]] = []
    cursor = int(sys_ids.numel())
    for s in range(num_slices):
        u_toks = torch.randint(16, 48, (3 + (s % 2),), generator=gen, dtype=torch.long)
        u_ids = torch.cat([torch.tensor([im_start, usr_id], dtype=torch.long), u_toks, torch.tensor([im_end])])
        items.append(
            ConversationItem(
                type="text",
                value=u_ids,
                role="user",
                meta={
                    "labels": torch.full_like(u_ids, -100),
                    "attention_mask": torch.ones_like(u_ids),
                    _OMNI_TOKEN_LEN: int(u_ids.numel()),
                },
            )
        )
        cursor += int(u_ids.numel())

        a_prefix = torch.tensor([im_start, asst_id], dtype=torch.long)
        a_body = torch.randint(16, 48, (4 + (s % 2),), generator=gen, dtype=torch.long)
        a_end = torch.tensor([im_end], dtype=torch.long)
        a_ids = torch.cat([a_prefix, a_body, a_end])

        is_ghost = include_cut_slice and (s == num_slices - 1)
        if is_ghost:
            a_labels = torch.full_like(a_ids, -100)
        else:
            a_labels = torch.cat([torch.full_like(a_prefix, -100), a_body, a_end])

        # Assistant span in upstream `_collect_assistant_segments`: from `<|im_start|>` of the
        # assistant turn up to the next `<|im_start|>` (or end of sequence), i.e. `[cursor, cursor + len(a_ids))`.
        assistant_spans.append((cursor, cursor + int(a_ids.numel())))
        items.append(
            ConversationItem(
                type="text",
                value=a_ids,
                role="assistant",
                meta={
                    "labels": a_labels,
                    "attention_mask": torch.ones_like(a_ids),
                    _OMNI_TOKEN_LEN: int(a_ids.numel()),
                    "loss_mask": 0.0 if is_ghost else 1.0,
                },
            )
        )
        cursor += int(a_ids.numel())

    total_frames = num_slices * frames_per_slice
    codes = torch.randint(0, 50, (4, total_frames), generator=gen, dtype=torch.long)
    boundaries = [i * frames_per_slice for i in range(num_slices + 1)]
    turn_indices = list(range(num_slices))

    items[0].meta[DUPLEX_PRECOMPUTED_CODEC_KEY] = encode_codec_payload(codes, boundaries, turn_indices)
    items[0].meta[DUPLEX_ENCODED_FLAG] = True

    full_input_ids = torch.cat([it.value for it in items], dim=0).unsqueeze(0)
    full_labels = torch.cat([it.meta["labels"] for it in items], dim=0).unsqueeze(0)
    raw = {
        "input_ids": full_input_ids,
        "labels": full_labels,
        "assistant_spans": assistant_spans,
        "codes": codes,  # (G, T_total)
        "turn_boundaries": torch.tensor(boundaries, dtype=torch.long),
        "assistant_turn_indices": torch.tensor(turn_indices, dtype=torch.long),
        "assistant_total_count": num_slices,
    }
    return items, raw


def _build_reference_and_seed_omni_pair(
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    attn_implementation: str = "veomni_sdpa",
    seed: int = 2026,
) -> tuple[
    tuple[Qwen3OmniMoeThinkerForConditionalGeneration, Qwen3OmniMoeTalkerForConditionalGeneration],
    dict[str, torch.nn.Module],
]:
    """Construct an upstream monolithic Thinker+Talker pair and a weight-identical SeedOmni DuplexOmni dict."""
    thinker_dict, talker_dict, code2wav_dict = _toy_thinker_and_talker_dicts()
    ThinkerConfig = get_veomni_config_class(Qwen3OmniMoeThinkerConfig)
    ops = make_eager_ops_config(attn_implementation=attn_implementation)
    thinker_cfg = ThinkerConfig(**thinker_dict, ops_implementation=ops)
    thinker_cfg.text_config._attn_implementation = ops.attn_implementation
    thinker_cfg.text_config.ops_implementation = ops.to_dict()

    talker_cfg_hf = Qwen3OmniMoeTalkerConfig(**talker_dict)
    talker_cfg_hf._attn_implementation = "eager"
    talker_cfg_hf.text_config._attn_implementation = "eager"
    talker_cfg_hf.code_predictor_config._attn_implementation = "eager"

    torch.manual_seed(seed)
    ref_thinker = Qwen3OmniMoeThinkerForConditionalGeneration(thinker_cfg).to(device=device, dtype=dtype)
    ref_talker = Qwen3OmniMoeTalkerForConditionalGeneration(talker_cfg_hf).to(device=device, dtype=dtype)
    # Initialize fused MoE expert weights (transformers 5.x allocates them via torch.empty).
    with torch.no_grad():
        for name, p in ref_talker.named_parameters():
            if name.endswith(("experts.gate_up_proj", "experts.down_proj")):
                p.normal_(mean=0.0, std=0.02)

    te = OMNI_MODEL_REGISTRY["duplexomni_text_encoder"]()(
        OMNI_CONFIG_REGISTRY["duplexomni_text_encoder"]()(
            vocab_size=thinker_dict["text_config"]["vocab_size"],
            hidden_size=thinker_dict["text_config"]["hidden_size"],
            tie_word_embeddings=False,
            lm_head_bias=False,
            add_speech_system_prompt=False,
            publish_talker_prompt=True,
            ops_implementation=make_eager_ops_config(),
        )
    ).to(device=device, dtype=dtype)
    te._chat_template = DuplexOmniChatTemplate(_AlignFakeTokenizer(), add_speech_system_prompt=False)

    llm = OMNI_MODEL_REGISTRY["duplexomni_llm"]()(
        OMNI_CONFIG_REGISTRY["duplexomni_llm"]()(
            text_config=thinker_dict["text_config"],
            spatial_merge_size=thinker_dict["vision_config"]["spatial_merge_size"],
            position_id_per_seconds=thinker_dict["position_id_per_seconds"],
            accept_hidden_layer=talker_dict["accept_hidden_layer"],
            use_top_hidden=True,
            collect_thinker_states=True,
            ops_implementation=make_eager_ops_config(attn_implementation=attn_implementation),
        )
    ).to(device=device, dtype=dtype)

    talker = OMNI_MODEL_REGISTRY["duplexomni_talker"]()(
        OMNI_CONFIG_REGISTRY["duplexomni_talker"]()(
            talker_config=talker_dict,
            real_codec_tokens_per_turn=6,
            mtp_mode="single_pass",
            ops_implementation=make_eager_ops_config(attn_implementation="eager"),
        )
    ).to(device=device, dtype=dtype)

    codec = OMNI_MODEL_REGISTRY["duplexomni_codec"]()(
        OMNI_CONFIG_REGISTRY["duplexomni_codec"]()(
            code2wav_config=code2wav_dict,
            allow_missing_mimi_encoder=True,
            ops_implementation=make_eager_ops_config(),
        )
    ).to(device=device, dtype=dtype)

    # Route exact reference Thinker & Talker weights via DUPLEXOMNI_HF_LAYOUT.
    te_sd, llm_sd = {}, {}
    for k, v in ref_thinker.state_dict().items():
        routed = DUPLEXOMNI_HF_LAYOUT.route(f"thinker.{k}")
        if routed is None:
            continue
        mod_name, mod_key = routed
        if mod_name == "duplexomni_text_encoder":
            te_sd[mod_key] = v.detach().clone()
        elif mod_name == "duplexomni_llm":
            llm_sd[mod_key] = v.detach().clone()
    te.load_state_dict(te_sd, strict=True)
    llm.load_state_dict(llm_sd, strict=True)
    talker.talker.load_state_dict({k: v.detach().clone() for k, v in ref_talker.state_dict().items()}, strict=True)

    return (ref_thinker, ref_talker), {
        "duplexomni_text_encoder": te,
        "duplexomni_llm": llm,
        "duplexomni_talker": talker,
        "duplexomni_codec": codec,
    }


def _upstream_duplexomni_e2e_reference_forward(
    ref_thinker: Qwen3OmniMoeThinkerForConditionalGeneration,
    ref_talker: Qwen3OmniMoeTalkerForConditionalGeneration,
    raw: dict[str, Any],
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Exact standalone line-for-line replica of upstream ``MuyeHuang/DuplexOmni`` ``Qwen3OmniE2EModel.forward``."""
    input_ids = raw["input_ids"].to(device)  # (1, L)
    labels = raw["labels"].to(device)  # (1, L)
    seq_len = input_ids.shape[1]

    # 1. Thinker forward (post-RMSNorm top hidden state + shifted CE loss).
    thinker_embed = ref_thinker.model.language_model.embed_tokens(input_ids)  # (1, L, D)
    pos_3d = (
        torch.arange(seq_len, device=device, dtype=torch.long).view(1, 1, seq_len).expand(3, 1, seq_len).contiguous()
    )
    thinker_out = ref_thinker.model(
        inputs_embeds=thinker_embed,
        attention_mask=None,
        position_ids=pos_3d,
        use_cache=False,
        output_hidden_states=False,
    )
    thinker_top_hidden = thinker_out.last_hidden_state  # (1, L, D)
    thinker_logits = ref_thinker.lm_head(thinker_top_hidden)  # (1, L, V)
    thinker_loss = F.cross_entropy(
        thinker_logits[:, :-1, :].float().reshape(-1, thinker_logits.size(-1)),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )

    # 2. Talker assistant-only interleaved cross-slice forward (exact upstream `qwen3_omni_e2e.py`).
    # Match SeedOmni's detached trace boundary for joint training.
    t_embed = thinker_embed.detach()
    t_hidden = thinker_top_hidden.detach()
    talker_dtype = ref_talker.codec_head.weight.dtype
    codec_embed_fn = ref_talker.get_input_embeddings()
    predictor_embeds = ref_talker.code_predictor.get_input_embeddings()

    bos_emb = codec_embed_fn(torch.tensor([[ref_talker.config.codec_bos_id]], device=device, dtype=torch.long))
    eos_emb = codec_embed_fn(torch.tensor([[ref_talker.config.codec_eos_token_id]], device=device, dtype=torch.long))

    codes = raw["codes"].to(device)  # (G, T_total)
    boundaries = raw["turn_boundaries"].tolist()
    turn_indices = raw["assistant_turn_indices"].tolist()
    spans = raw["assistant_spans"]

    full_embeds_parts: list[torch.Tensor] = []
    label_parts: list[torch.Tensor] = []
    turn_infos: list[tuple[int, int, torch.Tensor]] = []
    cursor = 0

    for t_i, a_idx in enumerate(turn_indices):
        s_start, s_end = spans[a_idx]
        # Upstream `_build_talker_assistant_scaffold`: drops final token `[s_start : s_end - 1]`.
        c_t = ref_talker.text_projection(
            t_embed[:, s_start : s_end - 1, :].to(talker_dtype)
        ) + ref_talker.hidden_projection(t_hidden[:, s_start : s_end - 1, :].to(talker_dtype))
        c_start, c_end = boundaries[t_i], boundaries[t_i + 1]
        turn_codes = codes[:, c_start:c_end].unsqueeze(0)  # (1, G, K)
        k_len = int(turn_codes.shape[2])

        # Sum RVQ embeddings across all G groups.
        summed = codec_embed_fn(turn_codes[:, 0, :])
        for g in range(1, turn_codes.shape[1]):
            summed = summed + predictor_embeds[g - 1](turn_codes[:, g, :])

        target_inputs = torch.cat([bos_emb, summed, eos_emb], dim=1)  # (1, K+2, D)
        scaffold_len = int(c_t.shape[1])
        turn_labels = torch.cat(
            [
                torch.full((1, scaffold_len + 1), -100, dtype=torch.long, device=device),
                turn_codes[:, 0, :],
                torch.tensor([[ref_talker.config.codec_eos_token_id]], dtype=torch.long, device=device),
            ],
            dim=1,
        )
        full_embeds_parts.extend([c_t, target_inputs])
        label_parts.append(turn_labels)
        turn_infos.append((cursor + scaffold_len, k_len, turn_codes))
        cursor += scaffold_len + k_len + 2

    full_embeds = torch.cat(full_embeds_parts, dim=1)  # (1, S_talker, D)
    talker_labels = torch.cat(label_parts, dim=1)
    s_talker = full_embeds.shape[1]
    talker_pos = (
        torch.arange(s_talker, device=device, dtype=torch.long)
        .view(1, 1, s_talker)
        .expand(3, 1, s_talker)
        .contiguous()
    )

    talker_out = ref_talker.model(
        inputs_embeds=full_embeds,
        position_ids=talker_pos,
        use_cache=False,
        output_hidden_states=False,
    )
    talker_hidden = talker_out.last_hidden_state
    talker_logits = ref_talker.codec_head(talker_hidden)
    ar_loss = F.cross_entropy(
        talker_logits[:, :-1, :].float().reshape(-1, talker_logits.size(-1)),
        talker_labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )

    # 3. Upstream sequential `(G - 1)`-iteration Code Predictor MTP loss (`_compute_code_predictor_loss`).
    codec_hidden_cat = torch.cat([talker_hidden[:, hs : hs + kl, :] for hs, kl, _ in turn_infos], dim=1)
    mtp_codes_cat = torch.cat([tc for _, _, tc in turn_infos], dim=2)  # (1, G, T_all)
    n_tok = int(codec_hidden_cat.shape[1])
    d_dim = int(codec_hidden_cat.shape[2])
    hidden_flat = codec_hidden_cat.reshape(n_tok, 1, d_dim)
    layer0_emb = codec_embed_fn(mtp_codes_cat[:, 0, :]).reshape(n_tok, 1, d_dim)

    num_mtp_layers = int(mtp_codes_cat.shape[1]) - 1
    mtp_logits_per_group: list[torch.Tensor] = []
    mtp_loss_total = talker_logits.new_zeros((), dtype=torch.float32)
    for mtp_layer_idx in range(num_mtp_layers):
        emb_list = [hidden_flat, layer0_emb]
        for prev_layer in range(mtp_layer_idx):
            emb_list.append(predictor_embeds[prev_layer](mtp_codes_cat[:, prev_layer + 1, :]).reshape(n_tok, 1, d_dim))
        mtp_inputs = torch.cat(emb_list, dim=1).to(talker_dtype)
        cp_out = ref_talker.code_predictor.model(inputs_embeds=mtp_inputs, use_cache=False)
        group_logits = ref_talker.code_predictor.lm_head[mtp_layer_idx](cp_out.last_hidden_state)[:, -1, :]
        mtp_logits_per_group.append(group_logits)
        target_g = mtp_codes_cat[:, mtp_layer_idx + 1, :].reshape(-1)
        mtp_loss_total = mtp_loss_total + F.cross_entropy(group_logits.float(), target_g)

    mtp_loss = mtp_loss_total / max(num_mtp_layers, 1)
    mtp_logits = torch.stack(mtp_logits_per_group, dim=1)  # (N_tok, G-1, V)

    return {
        "thinker_logits": thinker_logits,
        "thinker_loss": thinker_loss,
        "talker_logits": talker_logits,
        "ar_loss": ar_loss,
        "mtp_logits": mtp_logits,
        "mtp_loss": mtp_loss,
        "total_loss": thinker_loss + ar_loss + mtp_loss,
    }


@pytest.mark.launch_plan(provider=_CI_CPU_1)
def test_duplexomni_matches_upstream_reference_logits_and_losses():
    """Exact fp32 numerical alignment of Thinker logits, Talker logits, MTP logits, losses & grads vs upstream."""
    device = torch.device("cpu")
    (ref_thinker, ref_talker), mods = _build_reference_and_seed_omni_pair(
        device=device, dtype=torch.float32, attn_implementation="veomni_sdpa", seed=2026
    )
    sample, raw = _make_duplex_sample(seed=303, num_slices=3, frames_per_slice=6, include_cut_slice=True)

    # 1. Run upstream MuyeHuang/DuplexOmni reference forward & backward.
    ref = _upstream_duplexomni_e2e_reference_forward(ref_thinker, ref_talker, raw, device=device)
    ref["total_loss"].backward()

    # 2. Run VeOmni SeedOmni DuplexOmni Joint graph forward & inspect intermediate logits + losses.
    te = mods["duplexomni_text_encoder"]
    llm = mods["duplexomni_llm"]
    talker = mods["duplexomni_talker"]
    codec = mods["duplexomni_codec"]

    omni_cfg = OmniConfig(
        _module_entries={k: {"model_path": k} for k in mods},
        training_graphs={"default": _JOINT_EDGES},
        generation_graphs={},
    )
    omni = OmniModel(omni_cfg, mods)
    # Run the composed graph directly to exercise every hook + TrainNodeRunner.
    out = omni.forward({"conversation_list": [sample]}, node_runner=TrainNodeRunner())
    omni_total_loss = out["loss"]
    omni_thinker_loss = out["losses"]["duplexomni_text_encoder.decode"]
    omni_talker_loss = out["losses"]["duplexomni_talker.forward"]
    omni_total_loss.backward()

    # Also capture exact logits on a clean no_grad inspection pass using the identical weights.
    sample_inspect, _ = _make_duplex_sample(seed=303, num_slices=3, frames_per_slice=6, include_cut_slice=True)
    with torch.no_grad():
        te.encode_post(**te.encode(**te.encode_pre([sample_inspect])))
        llm.forward_post(**llm.forward(**llm.forward_pre([sample_inspect])))
        codec.encode_post(**codec.encode(**codec.encode_pre([sample_inspect])))
        thinker_hidden_flat = torch.cat([it.value for it in sample_inspect], dim=0).unsqueeze(0)
        omni_thinker_logits = te.lm_head(thinker_hidden_flat)

        pre = talker.forward_pre([sample_inspect])
        score = talker.score_sample(
            thinker_embed=pre["thinker_embeds"][0],
            thinker_hidden=pre["thinker_hiddens"][0],
            talker_prompt=pre["talker_prompts"][0],
            codec_targets=pre["codec_targets"][0],
            return_logits=True,
        )
        omni_talker_logits = score.talker_logits
        omni_mtp_logits = score.mtp_logits
        omni_ar_loss = score.ar_sum / score.ar_count
        omni_mtp_loss = score.mtp_sum / score.mtp_count

    def _report_diff(name: str, actual: torch.Tensor, expected: torch.Tensor, atol: float = 1e-5, rtol: float = 1e-5):
        diff = (actual.float() - expected.float()).abs()
        max_abs = float(diff.max().item())
        denom = expected.float().abs().clamp_min(1e-8)
        max_rel = float((diff / denom).max().item())
        print(f"[DuplexOmni Align] {name}: max_abs={max_abs:.3e}, max_rel={max_rel:.3e}")
        assert torch.allclose(actual.float(), expected.float(), atol=atol, rtol=rtol), (
            f"{name} mismatch: max_abs={max_abs:.3e}, max_rel={max_rel:.3e}"
        )

    _report_diff("thinker_logits", omni_thinker_logits, ref["thinker_logits"])
    _report_diff("thinker_ce_loss", omni_thinker_loss.detach(), ref["thinker_loss"].detach())
    _report_diff("talker_logits", omni_talker_logits, ref["talker_logits"])
    _report_diff("talker_ar_loss", omni_ar_loss, ref["ar_loss"].detach())
    _report_diff("mtp_logits", omni_mtp_logits, ref["mtp_logits"])
    _report_diff("mtp_loss", omni_mtp_loss, ref["mtp_loss"].detach())
    _report_diff("talker_plus_mtp_loss", omni_talker_loss.detach(), (ref["ar_loss"] + ref["mtp_loss"]).detach())
    _report_diff("joint_total_loss", omni_total_loss.detach(), ref["total_loss"].detach())

    # Verify parameter gradients match across BOTH Thinker and Talker (+MTP).
    ref_thinker_grads = {}
    for k, p in ref_thinker.named_parameters():
        if p.grad is not None:
            routed = DUPLEXOMNI_HF_LAYOUT.route(f"thinker.{k}")
            if routed is not None:
                ref_thinker_grads[routed] = p.grad.detach()

    for mod_name in ("duplexomni_text_encoder", "duplexomni_llm"):
        for pname, p in mods[mod_name].named_parameters():
            if (mod_name, pname) in ref_thinker_grads:
                assert p.grad is not None, f"Missing grad on {mod_name}.{pname}"
                assert torch.allclose(
                    p.grad.float(), ref_thinker_grads[(mod_name, pname)].float(), atol=1e-4, rtol=1e-4
                ), (
                    f"Thinker grad mismatch on {mod_name}.{pname}: "
                    f"max_abs={(p.grad - ref_thinker_grads[(mod_name, pname)]).abs().max().item():.3e}"
                )

    for pname, p in talker.talker.named_parameters():
        ref_p = dict(ref_talker.named_parameters())[pname]
        if ref_p.grad is not None:
            assert p.grad is not None, f"Missing Talker grad on {pname}"
            assert torch.allclose(p.grad.float(), ref_p.grad.float(), atol=1e-4, rtol=1e-4), (
                f"Talker grad mismatch on {pname}: max_abs={(p.grad - ref_p.grad).abs().max().item():.3e}"
            )


def _run_joint_step(mods: dict[str, torch.nn.Module], conversations: list[list[ConversationItem]]) -> dict[str, Any]:
    omni_cfg = OmniConfig(
        _module_entries={k: {"model_path": k} for k in mods},
        training_graphs={"default": _JOINT_EDGES},
        generation_graphs={},
    )
    omni = OmniModel(omni_cfg, mods)
    return omni.forward({"conversation_list": conversations}, node_runner=TrainNodeRunner())


def _collect_grads(mods: dict[str, torch.nn.Module]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for mod_name in ("duplexomni_text_encoder", "duplexomni_llm", "duplexomni_talker"):
        for pname, p in mods[mod_name].named_parameters():
            if p.grad is not None:
                g = p.grad.full_tensor().detach().clone() if isinstance(p.grad, DTensor) else p.grad.detach().clone()
                out[f"{mod_name}.{pname}"] = g
    return out


def _distributed_alignment_worker(
    rank: int,
    rendezvous: str,
    out_dir: str,
    device_type: str,
    use_bf16: bool,
) -> None:
    world = 2
    if device_type != "cpu":
        get_torch_device().set_device(rank)
        device = torch.device(f"{device_type}:{rank}")
        backend = get_dist_comm_backend()
    else:
        device = torch.device("cpu")
        backend = "gloo"

    dist.init_process_group(backend, init_method=f"file://{rendezvous}", world_size=world, rank=rank)
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32) if use_bf16 else None
    shard_extra = {"mp_policy": mp_policy} if mp_policy is not None else {}
    loss_atol, loss_rtol = (5e-3, 5e-3) if use_bf16 else (1e-5, 1e-5)
    grad_atol, grad_rtol = (2e-2, 2e-2) if use_bf16 else (2e-4, 2e-4)

    try:
        # Reference parallel state (sp=1, dp=1) for local eager baseline on full 2-sample batch.
        _init_parallel_state(dp_size=world, ulysses_size=1, dp_mode="ddp", device_type=device_type, name="eager_ref")
        modes = ("fsdp2_dp2", "fsdp2_sp2") if device_type == "cpu" else ("fsdp2_dp2", "fsdp2_sp2", "fsdp2_ep2")
        ps_map = {
            "fsdp2_dp2": _init_parallel_state(
                dp_size=world,
                dp_shard_size=world,
                ulysses_size=1,
                dp_mode="fsdp2",
                device_type=device_type,
                name="fsdp2_dp2",
            ),
            "fsdp2_sp2": _init_parallel_state(
                dp_size=1,
                dp_shard_size=1,
                ulysses_size=world,
                dp_mode="fsdp2",
                device_type=device_type,
                name="fsdp2_sp2",
            ),
        }
        if "fsdp2_ep2" in modes:
            ps_map["fsdp2_ep2"] = _init_parallel_state(
                dp_size=world,
                dp_shard_size=world,
                ulysses_size=1,
                dp_mode="fsdp2",
                device_type=device_type,
                extra_parallel_sizes=(world,),
                extra_parallel_names=("ep",),
                name="fsdp2_ep2",
            )

        with use_parallel_state("eager_ref"):
            _, ref_mods = _build_reference_and_seed_omni_pair(device=device, dtype=dtype, seed=4040)
            s0_ref, _ = _make_duplex_sample(seed=501, num_slices=2, frames_per_slice=6, include_cut_slice=False)
            s1_ref, _ = _make_duplex_sample(seed=502, num_slices=2, frames_per_slice=6, include_cut_slice=True)
            ref_out = _run_joint_step(ref_mods, [s0_ref, s1_ref])
            ref_loss = ref_out["loss"]
            ref_loss.backward()
            ref_grads = _collect_grads(ref_mods)
            ref_losses_map = {k: float(v.detach().item()) for k, v in ref_out["losses"].items()}

        reports: dict[str, Any] = {}
        for mode_name in modes:
            _, mods = _build_reference_and_seed_omni_pair(device=device, dtype=dtype, seed=4040)
            te = mods["duplexomni_text_encoder"]
            llm = mods["duplexomni_llm"]
            talker = mods["duplexomni_talker"]
            ps = ps_map[mode_name]

            with use_parallel_state(mode_name):
                # Shard Thinker text_encoder, Thinker LLM, and Talker under FSDP2.
                fully_shard(te.embed_tokens, mesh=ps.fsdp_mesh, reshard_after_forward=True, **shard_extra)
                fully_shard(te, mesh=ps.fsdp_mesh, **shard_extra)

                if mode_name == "fsdp2_ep2":
                    # Apply Thinker LLM's MoE Expert Parallel plan (ep=2) before FSDP2 wrapping.
                    plan = llm.get_parallel_plan()
                    plan.apply(llm, {"ep": ps.extra_parallel_fsdp_device_mesh["ep"]})
                    ep_fsdp_mesh = ps.extra_parallel_fsdp_device_mesh["ep"]["ep_fsdp"]
                    for layer in llm.language_model.layers:
                        fully_shard(layer.mlp.experts, mesh=ep_fsdp_mesh, **shard_extra)
                        fully_shard(layer, mesh=ps.fsdp_mesh, reshard_after_forward=True, **shard_extra)
                    fully_shard(llm, mesh=ps.fsdp_mesh, **shard_extra)
                else:
                    for layer in llm.language_model.layers:
                        fully_shard(layer, mesh=ps.fsdp_mesh, reshard_after_forward=True, **shard_extra)
                    fully_shard(llm, mesh=ps.fsdp_mesh, **shard_extra)

                for layer in talker.talker.model.layers:
                    fully_shard(layer, mesh=ps.fsdp_mesh, reshard_after_forward=True, **shard_extra)
                fully_shard(talker, mesh=ps.fsdp_mesh, **shard_extra)

                s0, _ = _make_duplex_sample(seed=501, num_slices=2, frames_per_slice=6, include_cut_slice=False)
                s1, _ = _make_duplex_sample(seed=502, num_slices=2, frames_per_slice=6, include_cut_slice=True)
                local_batch = [s0, s1] if mode_name == "fsdp2_sp2" else [[s0], [s1]][rank]

                out = _run_joint_step(mods, local_batch)
                loss = out["loss"]
                loss.backward()
                omni_grads = _collect_grads(mods)
                losses_map = {k: float(v.detach().item()) for k, v in out["losses"].items()}

            loss_match = bool(
                torch.allclose(loss.detach().float(), ref_loss.detach().float(), atol=loss_atol, rtol=loss_rtol)
            )
            max_grad_abs = 0.0
            mismatches: list[str] = []
            for key, ref_g in ref_grads.items():
                actual_g = omni_grads.get(key)
                if actual_g is None:
                    mismatches.append(f"missing:{key}")
                    continue
                if mode_name == "fsdp2_ep2" and actual_g.shape != ref_g.shape:
                    # Expert parameters are sharded along dim 0 across EP ranks (`num_experts // ep_size` per rank).
                    ep_group = ps.extra_parallel_fsdp_device_mesh["ep"]["ep"].get_group()
                    gathered = [torch.empty_like(actual_g) for _ in range(world)]
                    dist.all_gather(gathered, actual_g.contiguous(), group=ep_group)
                    actual_g = torch.cat(gathered, dim=0)
                diff = float((actual_g.float() - ref_g.float()).abs().max().item())
                max_grad_abs = max(max_grad_abs, diff)
                if not torch.allclose(actual_g.float(), ref_g.float(), atol=grad_atol, rtol=grad_rtol):
                    mismatches.append(f"{key}(diff={diff:.3e})")

            reports[mode_name] = {
                "loss_match": loss_match,
                "loss": float(loss.detach().item()),
                "ref_loss": float(ref_loss.detach().item()),
                "losses": losses_map,
                "ref_losses": ref_losses_map,
                "max_grad_abs": max_grad_abs,
                "grad_mismatches": mismatches,
            }

        Path(out_dir, f"rank{rank}.json").write_text(json.dumps(reports), encoding="utf-8")
    finally:
        clear_parallel_state()
        dist.destroy_process_group()


@pytest.mark.launch_plan(provider=_CI_CPU_2)
def test_duplexomni_fsdp2_sp_ep_align_cpu(tmp_path: Path):
    """Eager single-device vs FSDP2 (DP=2) and FSDP2+SP=2 on CPU (gloo, fp32)."""
    out_dir = tmp_path / "duplex_fsdp2_cpu"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp.spawn(
        _distributed_alignment_worker,
        args=(str(out_dir / "rendezvous"), str(out_dir), "cpu", False),
        nprocs=2,
        join=True,
    )
    for rank in range(2):
        reports = json.loads((out_dir / f"rank{rank}.json").read_text(encoding="utf-8"))
        assert set(reports) == {"fsdp2_dp2", "fsdp2_sp2"}
        for mode, rep in reports.items():
            if rank == 0:
                print(
                    f"[CPU {mode}] loss={rep['loss']:.6f} ref={rep['ref_loss']:.6f} "
                    f"max_grad_abs={rep['max_grad_abs']:.3e}"
                )
            assert rep["loss_match"], (rank, mode, rep)
            assert not rep["grad_mismatches"], (rank, mode, rep)


@pytest.mark.launch_plan(provider=_CI_ACCELERATOR_2)
@pytest.mark.skipif(
    not (IS_CUDA_AVAILABLE or IS_NPU_AVAILABLE) or runner_device_count() < 2,
    reason="requires >=2 CUDA or NPU devices",
)
def test_duplexomni_fsdp2_sp_ep_align_accelerator(tmp_path: Path):
    """Eager single-device vs FSDP2 (DP=2), FSDP2+SP=2, and FSDP2+EP=2 on 2 GPUs (NCCL, bf16)."""
    out_dir = tmp_path / "duplex_fsdp2_acc"
    out_dir.mkdir(parents=True, exist_ok=True)
    mp.spawn(
        _distributed_alignment_worker,
        args=(str(out_dir / "rendezvous"), str(out_dir), get_device_type(), True),
        nprocs=2,
        join=True,
    )
    for rank in range(2):
        reports = json.loads((out_dir / f"rank{rank}.json").read_text(encoding="utf-8"))
        assert set(reports) == {"fsdp2_dp2", "fsdp2_sp2", "fsdp2_ep2"}
        for mode, rep in reports.items():
            assert rep["loss_match"], (rank, mode, rep)
            assert not rep["grad_mismatches"], (rank, mode, rep)
