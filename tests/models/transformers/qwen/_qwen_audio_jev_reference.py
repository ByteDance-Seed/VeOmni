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

"""Test reference assembled from upstream Transformers modules for qwen_audio_jev tests."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config as HFQwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer as HFQwen3DecoderLayer
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm as HFQwen3RMSNorm
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding as HFQwen3RotaryEmbedding
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel as HFQwen3_5TextModel

from veomni.models.transformers.qwen_audio_jev.modeling_qwen_audio_jev import AUDIO_INPUT_INDEX, IGNORE_INDEX


class _Conv(nn.Module):
    def __init__(self, inputs: int, outputs: int):
        super().__init__()
        self.conv = nn.Conv1d(inputs, outputs, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class _RefAudioEncoder(nn.Module):
    def __init__(self, audio: dict):
        super().__init__()
        self.conv1 = _Conv(audio["input_size"], audio["conv_dim"])
        self.conv2 = _Conv(audio["conv_dim"], audio["encoder_dim"])
        self.block_size = audio["block_causal_size"]
        cfg = HFQwen3Config(
            hidden_size=audio["encoder_dim"],
            intermediate_size=audio["intermediate_size"],
            num_hidden_layers=audio["num_blocks"],
            num_attention_heads=audio["attention_heads"],
            num_key_value_heads=audio["kv_heads"],
            head_dim=audio["head_dim"],
            rms_norm_eps=audio["rms_norm_eps"],
            hidden_act="silu",
            attention_bias=False,
            attention_dropout=0.0,
            max_position_embeddings=audio["window_size"],
            rope_parameters={"rope_type": "default", "rope_theta": audio["rope_theta"]},
            use_cache=False,
            tie_word_embeddings=False,
            layer_types=["full_attention"] * audio["num_blocks"],
        )
        cfg._attn_implementation = "sdpa"
        self.rotary_emb = HFQwen3RotaryEmbedding(cfg)
        self.layers = nn.ModuleList([HFQwen3DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.norm = HFQwen3RMSNorm(audio["encoder_dim"], eps=cfg.rms_norm_eps)

    def forward(self, speech, lengths):
        x = F.gelu(self.conv1(speech.transpose(1, 2)))
        x = F.gelu(self.conv2(x)).transpose(1, 2)
        lengths = ((lengths + 1) // 2 + 1) // 2
        valid = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
        positions = torch.arange(x.shape[1], device=x.device)
        blocks = positions // self.block_size
        mask = valid[:, None, None, :] & (blocks[None, :] <= blocks[:, None])
        pos = self.rotary_emb(x, positions[None, :])
        for layer in self.layers:
            x = layer(x, attention_mask=mask, position_embeddings=pos)
        return self.norm(x).masked_fill(~valid[..., None], 0), lengths


class _RefAdaptor(nn.Module):
    def __init__(self, audio: dict, hidden_size: int):
        super().__init__()
        self.k = audio["adaptor_downsample_rate"]
        self.linear1 = nn.Linear(audio["encoder_dim"] * self.k, audio["adaptor_ffn_dim"])
        self.linear2 = nn.Linear(audio["adaptor_ffn_dim"], hidden_size)

    def forward(self, x):
        batch, time, size = x.shape
        chunks = (time + self.k - 1) // self.k
        x = F.pad(x, (0, 0, 0, chunks * self.k - time)).reshape(batch, chunks, size * self.k)
        return self.linear2(F.relu(self.linear1(x)))


class _RefHeads(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.choice = nn.Linear(config.hidden_size, config.max_choice_options)
        self.noul = nn.Linear(config.hidden_size, 1)
        self.score = nn.Linear(config.hidden_size, config.max_score_levels)


class RefJev(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.language_model = HFQwen3_5TextModel(config.text_config)
        self.audio_encoder = _RefAudioEncoder(config.audio_config)
        self.audio_adaptor = _RefAdaptor(config.audio_config, config.hidden_size)
        self.jev_decision_head = _RefHeads(config)

    def forward(self, input_ids, speech, feature_beg, feature_len, decision_positions):
        embeds = self.get_input_embeddings()(input_ids.clamp(min=0)).masked_fill(
            (input_ids == AUDIO_INPUT_INDEX)[..., None], 0
        )
        audio = self.config.audio_config
        pieces = []
        for clip in speech:
            chunks = []
            for start in range(0, clip.shape[0], audio["window_size"]):
                chunk = clip[start : start + audio["window_size"]][None]
                encoded, lengths = self.audio_encoder(chunk, torch.tensor([chunk.shape[1]]))
                adapted = self.audio_adaptor(encoded)[0]
                steps = (lengths + self.audio_adaptor.k - 1) // self.audio_adaptor.k
                chunks.append(adapted[: int(steps[0])])
            pieces.append(torch.cat(chunks, dim=0))
        for value, begin, count in zip(pieces, feature_beg, feature_len, strict=True):
            embeds[0, begin : begin + count] = value
        hidden = self.language_model(inputs_embeds=embeds, use_cache=False).last_hidden_state
        state = hidden[0, decision_positions]
        return (
            state,
            self.jev_decision_head.choice(state),
            self.jev_decision_head.noul(state).squeeze(-1),
            self.jev_decision_head.score(state),
        )

    def get_input_embeddings(self):
        return self.language_model.embed_tokens


def reference_losses(ref, row):
    beg, count = row["audio_spans"][0].tolist()
    state, choice, noul, score = ref(
        row["input_ids"][None],
        [row["audio_features"]],
        [int(beg)],
        [int(count)],
        [int(row["input_ids"].numel() - 1)],
    )
    if row["choice_labels"].item() != IGNORE_INDEX:
        loss = F.cross_entropy(choice[:, : int(row["choice_counts"].item())].float(), row["choice_labels"])
    elif row["noul_labels"].item() != IGNORE_INDEX:
        loss = F.binary_cross_entropy_with_logits(noul, row["noul_labels"])
    else:
        width = int(row["score_counts"].item())
        target = row["score_labels"][0].float()
        lower = target.floor()
        frac = target - lower
        dist = torch.zeros(width)
        dist[int(lower)] += 1 - frac
        dist[int(target.ceil())] += frac
        loss = -(dist * F.log_softmax(score[0, :width].float(), -1)).sum()
    return state, loss
