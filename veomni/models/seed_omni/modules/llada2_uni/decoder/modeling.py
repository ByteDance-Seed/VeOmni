# Copyright 2025 Bytedance Ltd. and/or its affiliates
# Copyright 2025 Alibaba Z-Image Team and The HuggingFace Team. All rights reserved.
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

"""LLaDA2.0-Uni image decoder OmniModule (VQ token ids -> PIL image via SigVQ + ZImage DiT + Flux VAE)."""

from __future__ import annotations

import gc
import json
import math
import os
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from ......utils.device import empty_cache
from ....graphs.generation_graph import FSM_SIGNAL_KEY
from ....mixins.base_mixin import BaseMixin
from ....mixins.metric_meter_mixin import MetricMeterMixin
from ....mixins.training_module_mixin import TrainingModuleMixin
from ....utils.conversation import ConversationItem
from ...module_modeling_base import PretrainedOmniModule
from .configuration import LladaUniDecoderConfig


SIGNAL_IMAGE_DONE = "image_complete"

ADALN_EMBED_DIM = 256
SEQ_MULTI_OF = 32
X_PAD_DIM = 64


# ── SigVQ semantic token extractor ────────────────────────────────────────────


class _LinearWrapper(nn.Module):
    """Wraps nn.Linear inside a ``.proj`` attribute to match diffusers checkpoint key format."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.proj = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class _SigVQFeedForward(nn.Module):
    """SiLU feed-forward matching diffusers key layout: ``net.0.proj`` / ``net.1`` / ``net.2``."""

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            _LinearWrapper(dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SigVQ(nn.Module):
    """Maps discrete VQ token IDs to continuous semantic feature vectors."""

    def __init__(self, vocab_size: int = 16384, inner_dim: int = 4096):
        super().__init__()
        self.prior_token_embedding = nn.Embedding(vocab_size, inner_dim)
        self.prior_projector = _SigVQFeedForward(dim=inner_dim, hidden_dim=inner_dim)
        self.requires_grad_(False)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.prior_projector(self.prior_token_embedding(token_ids))


# ── ZImage DiT decoder ────────────────────────────────────────────────────────


class _TimestepEmbedder(nn.Module):
    def __init__(self, out_size: int, mid_size: int | None = None, frequency_embedding_size: int = 256):
        super().__init__()
        if mid_size is None:
            mid_size = out_size
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, mid_size, bias=True),
            nn.SiLU(),
            nn.Linear(mid_size, out_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        with torch.amp.autocast(device_type=t.device.type, enabled=False):
            half = dim // 2
            freqs = torch.exp(
                -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) / half
            )
            args = t[:, None].float() * freqs[None]
            embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
            if dim % 2:
                embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
            return embedding

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        weight_dtype = self.mlp[0].weight.dtype
        compute_dtype = getattr(self.mlp[0], "compute_dtype", None)
        if weight_dtype.is_floating_point:
            t_freq = t_freq.to(weight_dtype)
        elif compute_dtype is not None:
            t_freq = t_freq.to(compute_dtype)
        return self.mlp(t_freq)


class _ZSingleStreamAttnProcessor:
    _attention_backend = None
    _parallel_config = None

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        freqs_cis: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del encoder_hidden_states
        try:
            from diffusers.models.attention_dispatch import dispatch_attention_fn

            has_dispatch = True
        except ImportError:
            dispatch_attention_fn = None
            has_dispatch = False

        query = attn.to_q(hidden_states).unflatten(-1, (attn.heads, -1))
        key = attn.to_k(hidden_states).unflatten(-1, (attn.heads, -1))
        value = attn.to_v(hidden_states).unflatten(-1, (attn.heads, -1))

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        if freqs_cis is not None:

            def _apply_rotary_emb(x_in: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
                with torch.amp.autocast(device_type=x_in.device.type, enabled=False):
                    x_c = torch.view_as_complex(x_in.float().reshape(*x_in.shape[:-1], -1, 2))
                    x_out = torch.view_as_real(x_c * freqs.unsqueeze(2)).flatten(3)
                    return x_out.type_as(x_in)

            query = _apply_rotary_emb(query, freqs_cis)
            key = _apply_rotary_emb(key, freqs_cis)

        dtype = query.dtype
        query, key = query.to(dtype), key.to(dtype)

        if has_dispatch:
            if attention_mask is not None and attention_mask.ndim == 2:
                attention_mask = attention_mask[:, None, None, :]
            hidden_states = dispatch_attention_fn(
                query,
                key,
                value,
                attn_mask=attention_mask,
                dropout_p=0.0,
                is_causal=False,
                backend=self._attention_backend,
                parallel_config=self._parallel_config,
            )
        else:
            q_t = query.transpose(1, 2)
            k_t = key.transpose(1, 2)
            v_t = value.transpose(1, 2)
            attn_mask = (
                attention_mask[:, None, None, :]
                if (attention_mask is not None and attention_mask.ndim == 2)
                else attention_mask
            )
            hidden_states = F.scaled_dot_product_attention(
                q_t, k_t, v_t, attn_mask=attn_mask, is_causal=False
            ).transpose(1, 2)

        hidden_states = hidden_states.flatten(2, 3).to(dtype)
        output = attn.to_out[0](hidden_states)
        if len(attn.to_out) > 1:
            output = attn.to_out[1](output)
        return output


def _select_per_token(
    value_noisy: torch.Tensor,
    value_clean: torch.Tensor,
    noise_mask: torch.Tensor,
    seq_len: int,
) -> torch.Tensor:
    noise_mask_expanded = noise_mask.unsqueeze(-1)
    return torch.where(
        noise_mask_expanded == 1,
        value_noisy.unsqueeze(1).expand(-1, seq_len, -1),
        value_clean.unsqueeze(1).expand(-1, seq_len, -1),
    )


class _ZFeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class _ZImageTransformerBlock(nn.Module):
    def __init__(
        self,
        layer_id: int,
        dim: int,
        n_heads: int,
        n_kv_heads: int,
        norm_eps: float,
        qk_norm: bool,
        modulation: bool = True,
    ):
        super().__init__()
        from diffusers.models.attention_processor import Attention
        from diffusers.models.normalization import RMSNorm

        del n_kv_heads
        self.dim = dim
        self.head_dim = dim // n_heads
        self.attention = Attention(
            query_dim=dim,
            cross_attention_dim=None,
            dim_head=dim // n_heads,
            heads=n_heads,
            qk_norm="rms_norm" if qk_norm else None,
            eps=1e-5,
            bias=False,
            out_bias=False,
            processor=_ZSingleStreamAttnProcessor(),
        )
        self.feed_forward = _ZFeedForward(dim=dim, hidden_dim=int(dim / 3 * 8))
        self.layer_id = layer_id
        self.attention_norm1 = RMSNorm(dim, eps=norm_eps)
        self.ffn_norm1 = RMSNorm(dim, eps=norm_eps)
        self.attention_norm2 = RMSNorm(dim, eps=norm_eps)
        self.ffn_norm2 = RMSNorm(dim, eps=norm_eps)
        self.modulation = modulation
        if modulation:
            self.adaLN_modulation = nn.Sequential(nn.Linear(min(dim, ADALN_EMBED_DIM), 4 * dim, bias=True))

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        freqs_cis: torch.Tensor,
        adaln_input: torch.Tensor | None = None,
        noise_mask: torch.Tensor | None = None,
        adaln_noisy: torch.Tensor | None = None,
        adaln_clean: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.modulation:
            seq_len = x.shape[1]
            if noise_mask is not None:
                mod_noisy = self.adaLN_modulation(adaln_noisy)
                mod_clean = self.adaLN_modulation(adaln_clean)
                s_msa_n, g_msa_n, s_mlp_n, g_mlp_n = mod_noisy.chunk(4, dim=1)
                s_msa_c, g_msa_c, s_mlp_c, g_mlp_c = mod_clean.chunk(4, dim=1)
                scale_msa = _select_per_token(1.0 + s_msa_n, 1.0 + s_msa_c, noise_mask, seq_len)
                scale_mlp = _select_per_token(1.0 + s_mlp_n, 1.0 + s_mlp_c, noise_mask, seq_len)
                gate_msa = _select_per_token(g_msa_n.tanh(), g_msa_c.tanh(), noise_mask, seq_len)
                gate_mlp = _select_per_token(g_mlp_n.tanh(), g_mlp_c.tanh(), noise_mask, seq_len)
            else:
                mod = self.adaLN_modulation(adaln_input)
                scale_msa, gate_msa, scale_mlp, gate_mlp = mod.unsqueeze(1).chunk(4, dim=2)
                gate_msa, gate_mlp = gate_msa.tanh(), gate_mlp.tanh()
                scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp

            attn_out = self.attention(
                self.attention_norm1(x) * scale_msa, attention_mask=attn_mask, freqs_cis=freqs_cis
            )
            x = x + gate_msa * self.attention_norm2(attn_out)
            x = x + gate_mlp * self.ffn_norm2(self.feed_forward(self.ffn_norm1(x) * scale_mlp))
        else:
            attn_out = self.attention(self.attention_norm1(x), attention_mask=attn_mask, freqs_cis=freqs_cis)
            x = x + self.attention_norm2(attn_out)
            x = x + self.ffn_norm2(self.feed_forward(self.ffn_norm1(x)))
        return x


class _FinalLayer(nn.Module):
    def __init__(self, hidden_size: int, out_channels: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(min(hidden_size, ADALN_EMBED_DIM), hidden_size, bias=True),
        )

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor | None = None,
        noise_mask: torch.Tensor | None = None,
        c_noisy: torch.Tensor | None = None,
        c_clean: torch.Tensor | None = None,
    ) -> torch.Tensor:
        seq_len = x.shape[1]
        if noise_mask is not None:
            scale = _select_per_token(
                1.0 + self.adaLN_modulation(c_noisy),
                1.0 + self.adaLN_modulation(c_clean),
                noise_mask,
                seq_len,
            )
        else:
            scale = (1.0 + self.adaLN_modulation(c)).unsqueeze(1)
        return self.linear(self.norm_final(x) * scale)


class _RopeEmbedder:
    def __init__(
        self,
        theta: float = 256.0,
        axes_dims: list[int] | tuple[int, ...] = (16, 56, 56),
        axes_lens: list[int] | tuple[int, ...] = (64, 128, 128),
    ):
        self.theta = theta
        self.axes_dims = list(axes_dims)
        self.axes_lens = list(axes_lens)
        self.freqs_cis: list[torch.Tensor] | None = None

    @staticmethod
    def precompute_freqs_cis(dim: list[int], end: list[int], theta: float = 256.0) -> list[torch.Tensor]:
        with torch.device("cpu"):
            freqs_cis = []
            for d, e in zip(dim, end):
                freqs = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float64, device="cpu") / d))
                timestep = torch.arange(e, device=freqs.device, dtype=torch.float64)
                freqs = torch.outer(timestep, freqs).float()
                freqs_cis.append(torch.polar(torch.ones_like(freqs), freqs).to(torch.complex64))
            return freqs_cis

    def __call__(self, ids: torch.Tensor) -> torch.Tensor:
        device = ids.device
        if self.freqs_cis is None:
            self.freqs_cis = [
                fc.to(device) for fc in self.precompute_freqs_cis(self.axes_dims, self.axes_lens, self.theta)
            ]
        elif self.freqs_cis[0].device != device:
            self.freqs_cis = [fc.to(device) for fc in self.freqs_cis]
        return torch.cat([self.freqs_cis[i][ids[:, i]] for i in range(len(self.axes_dims))], dim=-1)


class ZImageTransformer2DModel(nn.Module):
    """ZImage DiT image decoder used by LLaDA2.0-Uni's VQ-to-pixel pipeline."""

    def __init__(
        self,
        all_patch_size=(2,),
        all_f_patch_size=(1,),
        in_channels: int = 16,
        dim: int = 3840,
        n_layers: int = 30,
        n_refiner_layers: int = 2,
        n_heads: int = 30,
        n_kv_heads: int = 30,
        norm_eps: float = 1e-5,
        qk_norm: bool = True,
        cap_feat_dim: int = 2560,
        siglip_feat_dim: int | None = None,
        rope_theta: float = 256.0,
        t_scale: float = 1000.0,
        axes_dims=(32, 48, 48),
        axes_lens=(1024, 512, 512),
        **_ignored: Any,
    ) -> None:
        super().__init__()
        from diffusers.models.normalization import RMSNorm

        self.in_channels = in_channels
        self.out_channels = in_channels
        self.all_patch_size = tuple(all_patch_size)
        self.all_f_patch_size = tuple(all_f_patch_size)
        self.dim = dim
        self.n_heads = n_heads
        self.rope_theta = rope_theta
        self.t_scale = t_scale
        self.siglip_feat_dim = siglip_feat_dim

        all_x_embedder = {}
        all_final_layer = {}
        for patch_size, f_patch_size in zip(self.all_patch_size, self.all_f_patch_size):
            key = f"{patch_size}-{f_patch_size}"
            all_x_embedder[key] = nn.Linear(f_patch_size * patch_size * patch_size * in_channels, dim, bias=True)
            all_final_layer[key] = _FinalLayer(dim, patch_size * patch_size * f_patch_size * self.out_channels)
        self.all_x_embedder = nn.ModuleDict(all_x_embedder)
        self.all_final_layer = nn.ModuleDict(all_final_layer)

        self.noise_refiner = nn.ModuleList(
            [
                _ZImageTransformerBlock(1000 + i, dim, n_heads, n_kv_heads, norm_eps, qk_norm, modulation=True)
                for i in range(n_refiner_layers)
            ]
        )
        self.context_refiner = nn.ModuleList(
            [
                _ZImageTransformerBlock(i, dim, n_heads, n_kv_heads, norm_eps, qk_norm, modulation=False)
                for i in range(n_refiner_layers)
            ]
        )
        self.t_embedder = _TimestepEmbedder(min(dim, ADALN_EMBED_DIM), mid_size=1024)
        self.semantic_embedder = nn.Sequential(
            RMSNorm(cap_feat_dim, eps=norm_eps), nn.Linear(cap_feat_dim, dim, bias=True)
        )

        if siglip_feat_dim is not None:
            self.siglip_embedder = nn.Sequential(
                RMSNorm(siglip_feat_dim, eps=norm_eps), nn.Linear(siglip_feat_dim, dim, bias=True)
            )
            self.siglip_refiner = nn.ModuleList(
                [
                    _ZImageTransformerBlock(2000 + i, dim, n_heads, n_kv_heads, norm_eps, qk_norm, modulation=False)
                    for i in range(n_refiner_layers)
                ]
            )
            self.siglip_pad_token = nn.Parameter(torch.empty((1, dim)))
        else:
            self.siglip_embedder = None
            self.siglip_refiner = None
            self.siglip_pad_token = None

        self.x_pad_token = nn.Parameter(torch.empty((1, dim)))
        self.cap_pad_token = nn.Parameter(torch.empty((1, dim)))
        self.layers = nn.ModuleList(
            [_ZImageTransformerBlock(i, dim, n_heads, n_kv_heads, norm_eps, qk_norm) for i in range(n_layers)]
        )
        self.axes_dims = list(axes_dims)
        self.axes_lens = list(axes_lens)
        self.rope_embedder = _RopeEmbedder(theta=rope_theta, axes_dims=self.axes_dims, axes_lens=self.axes_lens)

    @staticmethod
    def _create_coordinate_grid(size: tuple[int, ...], start: tuple[int, ...] | None = None, device: Any = None):
        if start is None:
            start = (0,) * len(size)
        axes = [torch.arange(x0, x0 + span, dtype=torch.int32, device=device) for x0, span in zip(start, size)]
        return torch.stack(torch.meshgrid(axes, indexing="ij"), dim=-1)

    @staticmethod
    def _patchify_image(image: torch.Tensor, patch_size: int, f_patch_size: int):
        pH = pW = patch_size
        pF = f_patch_size
        C, F_len, H, W = image.size()
        F_t, H_t, W_t = F_len // pF, H // pH, W // pW
        patches = (
            image.view(C, F_t, pF, H_t, pH, W_t, pW)
            .permute(1, 3, 5, 2, 4, 6, 0)
            .reshape(F_t * H_t * W_t, pF * pH * pW * C)
        )
        return patches, (F_len, H, W), (F_t, H_t, W_t)

    def _pad_with_ids(
        self, feat: torch.Tensor, pos_grid_size: tuple[int, ...], pos_start: tuple[int, ...], device: Any
    ):
        ori_len = len(feat)
        pad_len = (-ori_len) % SEQ_MULTI_OF
        total_len = ori_len + pad_len
        ori_pos_ids = self._create_coordinate_grid(size=pos_grid_size, start=pos_start, device=device).flatten(0, 2)
        if pad_len > 0:
            pad_pos_ids = (
                self._create_coordinate_grid(size=(1, 1, 1), start=(0, 0, 0), device=device)
                .flatten(0, 2)
                .repeat(pad_len, 1)
            )
            pos_ids = torch.cat([ori_pos_ids, pad_pos_ids], dim=0)
            padded_feat = torch.cat([feat, feat[-1:].repeat(pad_len, 1)], dim=0)
            pad_mask = torch.cat(
                [
                    torch.zeros(ori_len, dtype=torch.bool, device=device),
                    torch.ones(pad_len, dtype=torch.bool, device=device),
                ]
            )
        else:
            pos_ids = ori_pos_ids
            padded_feat = feat
            pad_mask = torch.zeros(ori_len, dtype=torch.bool, device=device)
        return padded_feat, pos_ids, pad_mask, total_len

    def _prepare_sequence(
        self,
        feats: list[torch.Tensor],
        pos_ids: list[torch.Tensor],
        inner_pad_mask: list[torch.Tensor],
        pad_token: nn.Parameter,
        device: Any,
    ):
        seqlens = [len(f) for f in feats]
        feats_cat = torch.cat(feats, dim=0)
        feats_cat[torch.cat(inner_pad_mask)] = pad_token
        feats_padded = pad_sequence(list(feats_cat.split(seqlens, dim=0)), batch_first=True, padding_value=0.0)
        freqs = list(self.rope_embedder(torch.cat(pos_ids, dim=0)).split([len(p) for p in pos_ids], dim=0))
        freqs_padded = pad_sequence(freqs, batch_first=True, padding_value=0.0)[:, : feats_padded.shape[1]]
        attn_mask = torch.zeros((len(feats), max(seqlens)), dtype=torch.bool, device=device)
        for i, seq_len in enumerate(seqlens):
            attn_mask[i, :seq_len] = True
        return feats_padded, freqs_padded, attn_mask, seqlens

    def forward(
        self,
        x: list[torch.Tensor],
        t: torch.Tensor,
        cap_feats: list[torch.Tensor],
        patch_size: int = 2,
        f_patch_size: int = 1,
        return_dict: bool = False,
    ) -> tuple[list[torch.Tensor]]:
        del return_dict
        device = x[0].device
        adaln_input = self.t_embedder(t * self.t_scale).type_as(x[0])

        all_img_out, all_img_size, all_img_pos_ids, all_img_pad_mask = [], [], [], []
        all_cap_out, all_cap_pos_ids, all_cap_pad_mask = [], [], []
        for image, cap_feat in zip(x, cap_feats):
            cap_out, cap_pos, cap_pad, cap_len = self._pad_with_ids(
                cap_feat, (len(cap_feat) + (-len(cap_feat)) % SEQ_MULTI_OF, 1, 1), (1, 0, 0), device
            )
            all_cap_out.append(cap_out)
            all_cap_pos_ids.append(cap_pos)
            all_cap_pad_mask.append(cap_pad)
            img_patches, size, (F_t, H_t, W_t) = self._patchify_image(image, patch_size, f_patch_size)
            img_out, img_pos, img_pad, _ = self._pad_with_ids(
                img_patches, (F_t, H_t, W_t), (cap_len + 1, 0, 0), device
            )
            all_img_out.append(img_out)
            all_img_size.append(size)
            all_img_pos_ids.append(img_pos)
            all_img_pad_mask.append(img_pad)

        x_seqlens = [len(xi) for xi in all_img_out]
        x_emb = self.all_x_embedder[f"{patch_size}-{f_patch_size}"](torch.cat(all_img_out, dim=0))
        x_seq, x_freqs, x_mask, _ = self._prepare_sequence(
            list(x_emb.split(x_seqlens, dim=0)), all_img_pos_ids, all_img_pad_mask, self.x_pad_token, device
        )
        for layer in self.noise_refiner:
            x_seq = layer(x_seq, x_mask, x_freqs, adaln_input)

        cap_seqlens = [len(ci) for ci in all_cap_out]
        cap_emb = self.semantic_embedder(torch.cat(all_cap_out, dim=0))
        cap_seq, cap_freqs, cap_mask, _ = self._prepare_sequence(
            list(cap_emb.split(cap_seqlens, dim=0)), all_cap_pos_ids, all_cap_pad_mask, self.cap_pad_token, device
        )
        for layer in self.context_refiner:
            cap_seq = layer(cap_seq, cap_mask, cap_freqs)

        unified_list = [
            torch.cat([x_seq[i][: x_seqlens[i]], cap_seq[i][: cap_seqlens[i]]]) for i in range(len(x_seqlens))
        ]
        freqs_list = [
            torch.cat([x_freqs[i][: x_seqlens[i]], cap_freqs[i][: cap_seqlens[i]]]) for i in range(len(x_seqlens))
        ]
        unified_seqlens = [a + b for a, b in zip(x_seqlens, cap_seqlens)]
        unified = pad_sequence(unified_list, batch_first=True, padding_value=0.0)
        unified_freqs = pad_sequence(freqs_list, batch_first=True, padding_value=0.0)
        unified_mask = torch.zeros((len(x_seqlens), max(unified_seqlens)), dtype=torch.bool, device=device)
        for i, sl in enumerate(unified_seqlens):
            unified_mask[i, :sl] = True

        for layer in self.layers:
            unified = layer(unified, unified_mask, unified_freqs, adaln_input)
        unified = self.all_final_layer[f"{patch_size}-{f_patch_size}"](unified, c=adaln_input)

        pH = pW = patch_size
        pF = f_patch_size
        out_images = []
        for i, seq in enumerate(unified.unbind(dim=0)):
            F_len, H, W = all_img_size[i]
            ori_len = (F_len // pF) * (H // pH) * (W // pW)
            out_images.append(
                seq[:ori_len]
                .view(F_len // pF, H // pH, W // pW, pF, pH, pW, self.out_channels)
                .permute(6, 0, 3, 1, 4, 2, 5)
                .reshape(self.out_channels, F_len, H, W)
            )
        return (out_images,)


# ── Linear-velocity Euler / stochastic ODE decoder ────────────────────────────


def _create_decoder_model_fn(
    model: ZImageTransformer2DModel,
    cap_pos: list[torch.Tensor],
    cap_neg: list[torch.Tensor],
    cfg_scale: float,
    patch_size: int,
    f_patch_size: int,
    dtype: torch.dtype,
):
    n = len(cap_pos)
    doubled = cap_pos + cap_neg

    def fn(x: torch.Tensor, t: float | torch.Tensor) -> torch.Tensor:
        t_t = torch.tensor([t], device=x.device, dtype=torch.float32) if not isinstance(t, torch.Tensor) else t.float()
        if t_t.dim() == 0:
            t_t = t_t.unsqueeze(0)
        if t_t.shape[0] == 1 and x.shape[0] > 1:
            t_t = t_t.expand(x.shape[0])
        if cfg_scale > 0:
            out = model(
                x=list(x.to(dtype).repeat(2, 1, 1, 1, 1).unbind(0)),
                t=t_t.repeat(2),
                cap_feats=doubled,
                patch_size=patch_size,
                f_patch_size=f_patch_size,
                return_dict=False,
            )
            pos, neg = out[0][:n], out[0][n:]
            res = []
            for p, ng in zip(pos, neg):
                p, ng = p.float(), ng.float()
                pred = p + cfg_scale * (p - ng)
                on, nn_ = torch.linalg.vector_norm(p), torch.linalg.vector_norm(pred)
                if nn_ > on:
                    pred *= on / nn_
                res.append(pred)
            return torch.stack(res)
        out = model(
            x=list(x.to(dtype).unbind(0)),
            t=t_t,
            cap_feats=cap_pos,
            patch_size=patch_size,
            f_patch_size=f_patch_size,
            return_dict=False,
        )
        return torch.stack([o.float() for o in out[0]])

    return fn


def _sample_linear_velocity_ode(
    z: torch.Tensor,
    model_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    num_steps: int,
    time_shifting_factor: float = 6.0,
    stochast_ratio: float = 0.0,
) -> torch.Tensor:
    """Linear-path velocity ODE sampler (Euler for normal mode; stochastic re-noising for decoder-turbo)."""
    device = z.device
    if stochast_ratio == 0.0:
        t = torch.linspace(0.0, 1.0, num_steps, device=device)
        if time_shifting_factor:
            t = t / (t + time_shifting_factor - time_shifting_factor * t)
        cur = z.float()
        for i in range(len(t) - 1):
            dt = t[i + 1] - t[i]
            t_batch = torch.full((cur.size(0),), float(t[i].item()), device=device, dtype=torch.float32)
            cur = cur + model_fn(cur, t_batch).float() * dt
        return cur

    t_steps = torch.linspace(0.0, 1.0, num_steps + 1, dtype=torch.float64, device=device)
    x_cur = z.to(torch.float64)
    for t_cur, t_next in zip(t_steps[:-1], t_steps[1:]):
        t_batch = torch.full((x_cur.size(0),), float(t_cur.item()), device=device, dtype=x_cur.dtype)
        v = model_fn(x_cur, t_batch).to(torch.float64)
        t_exp = t_batch[(...,) + (None,) * (x_cur.dim() - 1)]
        x1_hat = (1.0 - t_exp) * v + x_cur
        x0_hat = x_cur - t_exp * v
        t_next_exp = torch.full_like(t_exp, float(t_next.item()))
        noi = torch.randn_like(x_cur)
        x_cur = t_next_exp * x1_hat + (1.0 - t_next_exp) * (
            x0_hat * ((1.0 - stochast_ratio) ** 0.5) + noi * (stochast_ratio**0.5)
        )
    return x_cur


@torch.inference_mode()
def decode_vq_tokens(
    token_ids: list[int],
    h: int,
    w: int,
    model_path: str,
    device: torch.device,
    resolution_multiplier: int = 2,
    num_steps: int = 50,
    decode_mode: str = "normal",
):
    """Decode VQ token IDs (without offset) into a PIL Image via SigVQ + ZImage DiT + Flux VAE."""
    from diffusers import AutoencoderKL
    from safetensors.torch import load_file
    from torchvision.transforms.functional import to_pil_image
    from tqdm import tqdm

    dtype = torch.bfloat16
    sigvq_path = os.path.join(model_path, "image_tokenizer", "sigvq_embedding.pt")
    decoder_dir = os.path.join(model_path, "decoder-turbo" if decode_mode == "decoder-turbo" else "decoder")
    vae_dir = os.path.join(model_path, "vae")

    # Stage 1: SigVQ -> semantic features
    extractor = SigVQ(vocab_size=16384, inner_dim=4096).to(device, dtype=dtype)
    extractor.load_state_dict(torch.load(sigvq_path, map_location=device, weights_only=True))
    extractor.eval()

    th = h * 16 * resolution_multiplier
    tw = w * 16 * resolution_multiplier
    tok = torch.tensor(token_ids).view(1, 1, h, w).float().to(device)
    up = F.interpolate(tok, scale_factor=2, mode="nearest").long().view(1, -1)
    cap_pos = [extractor(up).squeeze(0)]
    cap_neg = [torch.zeros_like(cap_pos[0])]

    del extractor
    gc.collect()
    empty_cache()

    # Stage 2: Diffusion ODE sampling
    with open(os.path.join(decoder_dir, "config.json")) as f:
        cfg = json.load(f)
    cfg["axes_lens"] = [32768, 1024, 1024]
    cfg["cap_feat_dim"] = 4096

    with torch.device("meta"):
        diff_model = ZImageTransformer2DModel(**cfg)
    diff_model.load_state_dict(
        load_file(os.path.join(decoder_dir, "model.safetensors"), device=str(device)), assign=True
    )
    diff_model = diff_model.to(dtype=dtype).eval()

    z = torch.randn([1, 16, 1, 2 * (th // 16), 2 * (tw // 16)], device=device)
    model_fn = _create_decoder_model_fn(
        diff_model,
        cap_pos,
        cap_neg,
        cfg_scale=0.0 if decode_mode == "decoder-turbo" else 1.0,
        patch_size=cfg.get("all_patch_size", (2,))[0],
        f_patch_size=cfg.get("all_f_patch_size", (1,))[0],
        dtype=dtype,
    )

    pbar = tqdm(total=num_steps, desc="Decoding", leave=False)

    def wrapped(x: torch.Tensor, t: torch.Tensor, _fn=model_fn) -> torch.Tensor:
        pbar.update(1)
        return _fn(x, t)

    samples = _sample_linear_velocity_ode(
        z,
        wrapped,
        num_steps=num_steps,
        time_shifting_factor=6.0,
        stochast_ratio=1.0 if decode_mode == "decoder-turbo" else 0.0,
    ).squeeze(2)
    pbar.close()

    del wrapped, diff_model, cap_pos, cap_neg, model_fn
    gc.collect()
    empty_cache()

    # Stage 3: VAE decode
    vae = AutoencoderKL.from_pretrained(vae_dir, torch_dtype=dtype).to(device).eval()
    s = (samples.to(dtype) / vae.config.scaling_factor) + vae.config.shift_factor
    px = ((vae.decode(s, return_dict=False)[0] + 1) / 2).clamp_(0, 1)

    del vae
    gc.collect()
    empty_cache()
    return to_pil_image(px[0].float())


# ── OmniModule wrapper ────────────────────────────────────────────────────────


class InferenceMixin:
    """FSM ``generate`` — decodes generated VQ token ids into a PIL image."""

    def generate(
        self,
        conversation_list: list[ConversationItem] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del generation_kwargs, kwargs
        vq_ids, grid = self._find_generated_vq(conversation_list or [])
        if vq_ids is None or grid is None:
            raise RuntimeError(
                "LladaUniDecoder.generate: no generated VQ tokens found on the conversation "
                "(expected meta['llada2_uni_gen_vq_ids'] + meta['llada2_uni_gen_grid'] from the "
                "VQ-generation stage)."
            )
        h, w = int(grid[0]), int(grid[1])
        image = self.decode(vq_token_ids=vq_ids, h=h, w=w)["image"]
        return {
            FSM_SIGNAL_KEY: SIGNAL_IMAGE_DONE,
            "generated": {"type": "image", "value": image},
            "conversation_list": conversation_list,
        }

    @staticmethod
    def _find_generated_vq(conversation_list: list[ConversationItem]):
        for part in reversed(conversation_list):
            vq = part.meta.get("llada2_uni_gen_vq_ids") if isinstance(part.meta, dict) else None
            grid = part.meta.get("llada2_uni_gen_grid") if isinstance(part.meta, dict) else None
            if vq is not None and grid is not None:
                return vq, grid
        return None, None


class MeterMixin(MetricMeterMixin):
    config: LladaUniDecoderConfig

    def estimate_flops(self, seqlens: list[int]) -> float:
        del seqlens
        return 0.0


class LladaUniDecoder(TrainingModuleMixin, BaseMixin, MeterMixin, InferenceMixin, PretrainedOmniModule):
    """VQ token ids -> image via SigVQ + ZImage DiT + Flux VAE (on-demand loaded)."""

    config_class = LladaUniDecoderConfig
    base_model_prefix = "llada2_uni_decoder"
    main_input_name = "vq_token_ids"
    supports_gradient_checkpointing = False
    _supports_sdpa = True
    _supports_flash_attn = True
    _supports_attention_backend = True

    def __init__(self, config: LladaUniDecoderConfig):
        super().__init__(config)
        self.config = config
        self.register_buffer("_anchor", torch.zeros(1), persistent=False)
        self._asset_dir: str | None = (
            getattr(config, "asset_dir", None) or getattr(config, "_name_or_path", None) or None
        )
        self._custom_decode_fn: Callable[..., Any] | None = None
        self.post_init()

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None) -> None:
        del gradient_checkpointing_kwargs
        return

    def gradient_checkpointing_disable(self) -> None:
        return

    def set_asset_dir(self, path: str) -> None:
        self._asset_dir = path

    def _resolve_asset_dir(self) -> str:
        from ....utils.hf_layout import read_hf_source

        candidates: list[str] = []
        if self._asset_dir:
            candidates.append(str(self._asset_dir))
        cfg_asset_dir = getattr(self.config, "asset_dir", None)
        if cfg_asset_dir:
            candidates.append(str(cfg_asset_dir))
        name_or_path = getattr(self.config, "_name_or_path", None)
        if name_or_path:
            path_str = str(name_or_path)
            candidates.append(path_str)
            parent = os.path.dirname(path_str)
            if parent:
                candidates.append(parent)
                source = read_hf_source(parent) or read_hf_source(path_str)
                if source is not None:
                    candidates.append(source.path)
        for candidate in candidates:
            if candidate and os.path.isdir(os.path.join(candidate, "decoder")):
                return candidate
        raise RuntimeError(
            "LladaUniDecoder: cannot find decoder assets. Expected a directory containing "
            "`decoder/`, `vae/`, `image_tokenizer/sigvq_embedding.pt` "
            f"(got asset_dir={self._asset_dir!r}, _name_or_path={name_or_path!r}). "
            "Run the convert step and load the module from that dir, or call `module.set_asset_dir(path)`."
        )

    @torch.inference_mode()
    def decode(self, vq_token_ids: Any, h: int, w: int) -> dict[str, Any]:
        if isinstance(vq_token_ids, torch.Tensor):
            vq_token_ids = vq_token_ids.reshape(-1).tolist()
        offset = int(self.config.image_token_offset)
        codes = [(int(t) - offset) if int(t) >= offset else int(t) for t in vq_token_ids]

        if self._custom_decode_fn is not None:
            image = self._custom_decode_fn(codes, int(h), int(w))
            return {"image": image}

        import torch.distributed as dist
        from PIL import Image

        if dist.is_initialized():
            err_box: list[str | None] = [None]
            image = None
            if dist.get_rank() == 0:
                try:
                    asset_dir = self._resolve_asset_dir()
                    image = decode_vq_tokens(
                        codes,
                        int(h),
                        int(w),
                        asset_dir,
                        self.device,
                        resolution_multiplier=int(self.config.resolution_multiplier),
                        num_steps=int(self.config.decoder_num_steps),
                        decode_mode=str(self.config.decode_mode),
                    )
                except Exception as exc:  # noqa: BLE001
                    err_box[0] = f"{type(exc).__name__}: {exc}"
            dist.broadcast_object_list(err_box, src=0)
            if err_box[0] is not None:
                raise RuntimeError(f"LladaUniDecoder rank 0 failed during decode_vq_tokens: {err_box[0]}")
            if dist.get_rank() != 0:
                image = Image.new("RGB", (int(w) * 16, int(h) * 16))
            return {"image": image}

        asset_dir = self._resolve_asset_dir()
        image = decode_vq_tokens(
            codes,
            int(h),
            int(w),
            asset_dir,
            self.device,
            resolution_multiplier=int(self.config.resolution_multiplier),
            num_steps=int(self.config.decoder_num_steps),
            decode_mode=str(self.config.decode_mode),
        )
        return {"image": image}

    def forward(self, **kwargs: Any) -> dict[str, Any]:  # type: ignore[override]
        return self.decode(**kwargs)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: Any, *args: Any, **kwargs: Any):
        """Load parameterless decoder from ``config.json`` when no weight file was written."""
        path_str = str(pretrained_model_name_or_path)
        has_weights = os.path.isdir(path_str) and any(
            fn.endswith((".safetensors", ".bin"))
            or fn in ("model.safetensors.index.json", "pytorch_model.bin.index.json")
            for fn in os.listdir(path_str)
        )
        if os.path.isdir(path_str) and not has_weights:
            config = kwargs.pop("config", None)
            device_map = kwargs.pop("device_map", None)
            if config is None:
                config = cls.config_class.from_pretrained(path_str)
            model = cls(config)
            model.name_or_path = path_str
            target_device: Any = None
            if isinstance(device_map, (str, torch.device)):
                if str(device_map) in ("auto", "balanced", "balanced_low_0", "sequential"):
                    from veomni.utils.device import get_device_id, get_device_type

                    dev_type = get_device_type()
                    target_device = f"{dev_type}:{get_device_id()}" if dev_type != "cpu" else "cpu"
                else:
                    target_device = device_map
            elif isinstance(device_map, dict):
                target_device = device_map.get("", device_map.get("_anchor"))
                if target_device is None and device_map:
                    unique = set(device_map.values())
                    if len(unique) == 1:
                        target_device = next(iter(unique))
            if isinstance(target_device, int):
                from veomni.utils.device import get_device_type

                target_device = f"{get_device_type()}:{target_device}"
            if target_device is not None and str(target_device) != "disk":
                model = model.to(target_device)
            return model
        return super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)

    def save_pretrained(
        self, save_directory: Any, *args: Any, save_module_weights: bool = True, **kwargs: Any
    ) -> None:
        if not any(True for _ in self.parameters()):
            save_module_weights = False
        super().save_pretrained(save_directory, *args, save_module_weights=save_module_weights, **kwargs)

    @property
    def device(self) -> torch.device:
        return self._anchor.device


__all__ = [
    "InferenceMixin",
    "LladaUniDecoder",
    "SIGNAL_IMAGE_DONE",
    "SigVQ",
    "ZImageTransformer2DModel",
    "decode_vq_tokens",
]
