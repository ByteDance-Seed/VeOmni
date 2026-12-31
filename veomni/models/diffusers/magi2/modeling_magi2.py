"""Trainable MAGI-2 diffusion transformer for precomputed video, audio and text features.

Architecture and checkpoint layout: SandAI-org/MAGI-2, inference/model/magi2.py @ 7d76568.
"""

from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import ModelOutput

from veomni.models.modeling_base import VeOmniPreTrainedModel

from .attention import FourierRope, Magi2Attention
from .configuration_magi2 import Magi2Config, sink_attention
from .layers import ForwardContext, GroupedLinear, RMSNorm, unweighted_norm
from .moe import Magi2Experts, Magi2MLP, Magi2MoELayer, Magi2Router, MlpNorm


@dataclass
class Magi2Output(ModelOutput):
    loss: dict[str, torch.Tensor] | None = None
    predictions: list[torch.Tensor] | None = None


class Magi2PreAdapter(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size * config.mhc_config["num_stream"]
        self.video_embedder = nn.Linear(config.video_in_channels, width, dtype=torch.float32)
        self.audio_embedder = nn.Linear(config.audio_in_channels, width, dtype=torch.float32)
        self.text_embedder = nn.Linear(config.text_in_channels, width, dtype=torch.float32)
        self.rope = FourierRope(config.hidden_size // config.num_heads_q, config.use_multimodal_rope)

    def forward(self, x, text, time_features, ctx):
        # A stable sort also preserves the order of the compact text features.
        video, audio, _ = x[ctx.perm].split(ctx.sizes)
        embedded = torch.cat(
            [
                self.video_embedder(video[:, : self.video_embedder.in_features].to(self.video_embedder.weight.dtype)),
                self.audio_embedder(audio[:, : self.audio_embedder.in_features].to(self.audio_embedder.weight.dtype)),
                self.text_embedder(text.to(self.text_embedder.weight.dtype)),
            ]
        )
        # Time features replace the leading channels, including on reference and text rows.
        return torch.cat((time_features[ctx.perm], embedded[:, time_features.size(1) :]), dim=-1)


class Magi2PostAdapter(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size * config.mhc_config["num_stream"]
        self.out_dim = max(config.video_in_channels, config.audio_in_channels)
        self.norm = unweighted_norm(config)
        self.final_linear_video = nn.Linear(width, config.video_in_channels, bias=False, dtype=torch.float32)
        self.final_linear_audio = nn.Linear(width, config.audio_in_channels, bias=False, dtype=torch.float32)

    def forward(self, hidden, ctx):
        video, audio, text = hidden.flatten(1).split(ctx.sizes)
        outputs = []
        for rows, proj in ((video, self.final_linear_video), (audio, self.final_linear_audio)):
            normed = self.norm(rows.float(), eps=1e-6) if rows.size(0) else rows.float()
            prediction = proj(normed.to(proj.weight.dtype)).float()
            outputs.append(F.pad(prediction, (0, self.out_dim - proj.out_features)))
        outputs.append(hidden.new_zeros((text.size(0), self.out_dim), dtype=torch.float32))
        return torch.cat(outputs)[ctx.inv_perm]


class Magi2HyperConnection(nn.Module):
    """Mix residual streams around one attention or feed-forward branch."""

    def __init__(self, config, modalities):
        super().__init__()
        n = config.mhc_config["num_stream"]
        self.norm = unweighted_norm(config)
        self.proj = GroupedLinear(n * config.hidden_size, n * (n + 2), modalities, dtype=torch.float32)
        self.bias = nn.Parameter(torch.zeros(n * (n + 2), dtype=torch.float32))

    def forward(self, streams, sizes):
        n = streams.size(1)
        flat = streams.flatten(1).float()
        logits = self.proj(self.norm(flat, eps=1e-6), sizes).float() + self.bias.float()
        read, write, residual = logits.split((n, n, n * n), dim=-1)
        # MAGI-2 uses 20 column/row Sinkhorn iterations, starting with a row softmax.
        mixing = residual.unflatten(-1, (n, n)).softmax(-1) + 1e-12
        for _ in range(20):
            for axis in (-2, -1):
                mixing = mixing / (mixing.sum(axis, keepdim=True) + 1e-12)
        weights = read.sigmoid().to(streams.dtype).unsqueeze(1)
        branch_input = torch.bmm(weights.float(), streams.float()).squeeze(1)
        # Route the residual through the same FSDP input as both mHC branches.
        # Splitting it outside the module changes BF16 gradient accumulation order.
        return (
            streams,
            branch_input.to(streams.dtype),
            (2 * write.sigmoid()).to(streams.dtype),
            mixing.to(streams.dtype),
        )

    @staticmethod
    def combine(streams, output, write, mixing):
        residual = torch.bmm(mixing.float(), streams.float())
        return (residual + write.float().unsqueeze(-1) * output.float().unsqueeze(1)).to(streams.dtype)


class Magi2Block(GradientCheckpointingLayer):
    def __init__(self, config, index):
        super().__init__()
        modalities = 3 if index in config.mm_layers else 1
        self.mhc_attn = Magi2HyperConnection(config, modalities)
        self.attention = Magi2Attention(config, modalities)
        self.mhc_mlp = Magi2HyperConnection(config, modalities)
        if index in config.moe_config.moe_layers:
            self.mlp = Magi2MoELayer(config)
        else:
            self.mlp = Magi2MLP(config, modalities)

    def forward(self, streams, rope, ctx):
        # This block owns the MLP projection. The separately sharded QKV weight
        # still has its storage dtype here, before the attention forward.
        projection = self.mlp.split_linear if isinstance(self.mlp, Magi2MoELayer) else self.mlp.gate_up_proj
        streams = streams.to(projection.weight.dtype)
        streams, x, write, mixing = self.mhc_attn(streams, ctx.sizes)
        streams = self.mhc_attn.combine(streams, self.attention(x, rope, ctx), write, mixing)
        streams, x, write, mixing = self.mhc_mlp(streams, ctx.sizes)
        return self.mhc_mlp.combine(streams, self.mlp(x, ctx), write, mixing)


class Magi2Transformer(VeOmniPreTrainedModel):
    """Native MAGI-2 DiT. Parameter paths match the released base safetensors index."""

    config_class = Magi2Config
    main_input_name = "x"
    _input_embed_layer = "pre_adapter"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Magi2Block", "AttentionProjection", "Magi2PreAdapter", "Magi2PostAdapter"]
    _activation_offload_target_classes = ["Magi2Block"]
    # BF16 rounds adjacent coordinates such as 256 and 257 to the same value.
    _fsdp_cast_forward_inputs = False

    def __init__(self, config: Magi2Config, attn_implementation=None, **kwargs):
        if attn_implementation is not None:
            config._attn_implementation = attn_implementation
        config.validate_build_prerequisites()
        super().__init__(config)
        self.pre_adapter = Magi2PreAdapter(config)
        self.block = nn.Module()
        self.block.layers = nn.ModuleList(Magi2Block(config, i) for i in range(config.num_layers))
        self.post_adapter = Magi2PostAdapter(config)
        self.post_init()

    @property
    def dtype(self):
        return self.block.layers[0].attention.linear_qkv.weight.dtype

    def _check_and_adjust_attn_implementation(self, attn_implementation, **kwargs):
        sink_attention(attn_implementation)
        return attn_implementation

    def get_ignore_modules_in_mixed_precision(self):
        """Keep adapters, stream mixing, gates, sinks, norms and routers in FP32.

        FSDP2 shards the two AttentionProjection children before wrapping the
        remaining attention parameters, so QKV and output still use mixed precision.
        """
        return (Magi2PreAdapter, Magi2PostAdapter, Magi2HyperConnection, Magi2Attention, MlpNorm, Magi2Router)

    def freeze_routed_experts(self):
        """Freeze only the two large expert banks. Keep the router and its input path differentiable."""
        for index in self.config.moe_config.moe_layers:
            experts = self.block.layers[index].mlp.moe_mlp
            experts.W_gate_up.requires_grad_(False)
            experts.W_down.requires_grad_(False)

    @torch.no_grad()
    def _init_weights(self, module):
        if isinstance(module, (Magi2Experts, Magi2Router, GroupedLinear)):
            module.reset_parameters()
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)
        elif isinstance(module, Magi2HyperConnection):
            nn.init.zeros_(module.bias)
        elif isinstance(module, Magi2Attention):
            nn.init.zeros_(module.sinks)
        else:
            super()._init_weights(module)

    def _predict(self, x, text, coords, modality, time_features, valid, modality_sizes):
        length = x.size(0)
        if (
            x.shape != (length, self.post_adapter.out_dim)
            or modality.shape != (length,)
            or coords.ndim != 2
            or coords.size(0) != length
        ):
            raise ValueError("Expected one latent, coordinate and modality row per sequence token.")
        if type(valid) is not int or not 0 < valid <= length:
            raise ValueError("valid must specify a non-empty prefix of the input sequence.")
        ctx = ForwardContext.from_modality(modality, valid, modality_sizes)
        if text.shape != (ctx.sizes[2], self.config.text_in_channels):
            raise ValueError("text must contain one feature vector per text token, including padding.")
        if (
            time_features.ndim != 2
            or time_features.size(0) != length
            or time_features.size(1) > self.pre_adapter.video_embedder.out_features
        ):
            raise ValueError("Expected time features per token fitting in the residual stream width.")

        rope = self.pre_adapter.rope(coords)
        hidden = self.pre_adapter(x, text, time_features, ctx)
        streams = hidden.unflatten(-1, (-1, self.config.hidden_size))
        for layer in self.block.layers:
            streams = layer(streams, rope, ctx)
        return self.post_adapter(streams, ctx)

    def _loss(self, prediction, target, modality, valid, loss_mask):
        if target.shape != prediction.shape or (loss_mask is not None and loss_mask.shape != modality.shape):
            raise ValueError("Expected training_target shaped like x and a per-row loss_mask.")
        # Average each modality independently so the number of video tokens cannot dilute the audio loss.
        losses = {}
        for index, (name, channels) in enumerate(
            (("mse_video", self.config.video_in_channels), ("mse_audio", self.config.audio_in_channels))
        ):
            selected = modality[:valid] == index
            if loss_mask is not None:
                selected = selected & loss_mask[:valid].bool()
            error = prediction[:valid, :channels] - target[:valid, :channels].float()
            error = error.masked_fill(~selected[:, None], 0)
            losses[name] = error.square().sum() / (selected.sum().clamp_min(1) * channels)
        return losses

    def forward(
        self,
        x: torch.Tensor | list[torch.Tensor],
        text: torch.Tensor | list[torch.Tensor],
        coords: torch.Tensor | list[torch.Tensor],
        modality: torch.Tensor | list[torch.Tensor],
        time_features: torch.Tensor | list[torch.Tensor],
        valid: int | list[int],
        *,
        modality_sizes: tuple[int, int, int] | list[tuple[int, int, int]] | None = None,
        training_target: torch.Tensor | list[torch.Tensor] | None = None,
        loss_mask: torch.Tensor | list[torch.Tensor] | None = None,
    ) -> Magi2Output:
        """Predict one joint sequence or a DiT microbatch of independent sequences in original row order.

        Pass latent rows [L, max(video_channels, audio_channels)], compact text features,
        coordinates [L, 10], modality IDs (video=0, audio=1, text=2), and per-row time features.
        On accelerators supply host modality counts including padding. Optional MSE targets
        use the same layout as x. Set loss_mask [L] to zero on reference rows. A microbatch
        averages samples equally, with zero contribution from a sample's absent modalities.
        """
        if isinstance(x, list):
            columns = (x, text, coords, modality, time_features, valid, modality_sizes, training_target, loss_mask)
            if not x or any(not isinstance(c, list) or len(c) != len(x) for c in columns if c is not None):
                raise ValueError("A MAGI-2 microbatch requires equal-length, non-empty lists.")
            samples = zip(*(c if c is not None else [None] * len(x) for c in columns), strict=True)
        else:
            samples = [(x, text, coords, modality, time_features, valid, modality_sizes, training_target, loss_mask)]
        predictions, losses = [], []
        for latents, features, positions, ids, times, length, sizes, target, mask in samples:
            # Keep FP32 adapters, gates and stream mixing even under ambient mixed precision.
            with torch.autocast(latents.device.type, enabled=False) if not latents.is_meta else nullcontext():
                prediction = self._predict(latents, features, positions, ids, times, length, sizes)
            predictions.append(prediction)
            if target is not None:
                losses.append(self._loss(prediction, target, ids, length, mask))
        loss = None
        if losses:
            if len(losses) != len(predictions):
                raise ValueError("Supply training targets for every sample or none.")
            loss = {key: torch.stack([sample[key] for sample in losses]).mean() for key in losses[0]}
        return Magi2Output(loss=loss, predictions=predictions)
