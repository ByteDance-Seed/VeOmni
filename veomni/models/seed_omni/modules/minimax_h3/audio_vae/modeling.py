"""MiniMax-H3 Audio VAE SeedOmni module (32 kHz stereo codec).

Standalone single-file implementation of ``MiniMaxH3AudioVAE`` and its SeedOmni
module wrapper ``MiniMaxH3AudioVaeModule``.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter

from veomni.data.seed_omni.utils.media_metadata import AUDIO_METADATA_KEY, AudioMetadata
from veomni.data.seed_omni.utils.video import VideoInputs
from veomni.ops import VeomniOp

from ....mixins.base_mixin import BaseMixin
from ....mixins.offline_encoding_mixin import OfflineEncodingMixin
from ....mixins.training_module_mixin import TrainingModuleMixin, post_forward, pre_forward
from ....utils.conversation import ConversationItem, iter_desired_items
from ...module_modeling_base import PretrainedOmniModule
from ..item_meta import AUDIO_LATENT_KEY, COND_KIND_KEY, LATENT_GEOMETRY_KEY, REF_INDEX_KEY
from .configuration import MiniMaxH3AudioVaeConfig
from .processing import MiniMaxH3AudioVaePreprocessor


def _bind_minimax_attention(module: nn.Module, *, is_causal: bool, impl: str | None = None, config=None) -> None:
    """Attach the configured ``attention/standard`` handle and HF interface attrs."""
    if impl is None:
        impl = config.ops_config.attn_implementation if config is not None else "veomni_sdpa"
    num_heads = module.num_heads
    module.veomni_attn = VeomniOp("attention", "standard", impl)
    module.is_causal = is_causal
    module.layer_idx = getattr(module, "layer_idx", None)
    module.num_key_value_heads = num_heads
    module.num_key_value_groups = 1
    module.config = SimpleNamespace(_attn_implementation=impl)


def _minimax_attention(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    scaling: float | None = None,
    sliding_window: int | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Run interned attention on ``(B, H, S, D)`` and return the same layout."""
    output, _ = module.veomni_attn(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout=0.0,
        scaling=scaling,
        sliding_window=sliding_window,
        is_causal=module.is_causal,
        skip_ulysses=True,
        **kwargs,
    )
    return output.transpose(1, 2)


class WarpedTensor(torch.nn.Module):
    def __init__(self, weight=None, shape=None):
        super().__init__()
        if weight is not None:
            self.weight = torch.nn.Parameter(weight)
        else:
            self.weight = torch.nn.Parameter(torch.empty(shape))

    def forward(self):
        return self.weight


class WeightNormedConv1d(torch.nn.Module):
    """Weight-normalized Conv1d with float32 norm computation."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
        padding_mode="zeros",
        device=None,
        dtype=None,
    ):
        del padding_mode, device, dtype
        super().__init__()
        self.weight_g = torch.nn.Parameter(torch.empty((out_channels, 1, 1)))
        self.weight_v = torch.nn.Parameter(torch.empty((out_channels, in_channels, kernel_size)))
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        if bias:
            self.bias = torch.nn.Parameter(torch.empty((out_channels,)))
        else:
            self.bias = None

    def forward(self, input):
        dtype = self.weight_g.dtype
        weight = (
            self.weight_g.float() * self.weight_v.float() / torch.norm(self.weight_v.float(), dim=(1, 2), keepdim=True)
        ).to(dtype)
        return torch.nn.functional.conv1d(
            input, weight, self.bias, self.stride, self.padding, self.dilation, self.groups
        )


class WeightNormedConvTranspose1d(torch.nn.Module):
    """Weight-normalized ConvTranspose1d with float32 norm computation."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        output_padding=0,
        dilation=1,
        groups=1,
        bias=True,
        padding_mode="zeros",
        device=None,
        dtype=None,
    ):
        del padding_mode, device, dtype
        super().__init__()
        self.weight_g = torch.nn.Parameter(torch.empty((in_channels, 1, 1)))
        self.weight_v = torch.nn.Parameter(torch.empty((in_channels, out_channels, kernel_size)))
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = (padding,)
        self.output_padding = output_padding
        self.dilation = dilation
        self.groups = groups
        if bias:
            self.bias = torch.nn.Parameter(torch.empty((out_channels,)))
        else:
            self.bias = None

    def _output_padding(
        self,
        input,
        output_size: list[int] | None,
        stride: list[int],
        padding: list[int],
        kernel_size: list[int],
        num_spatial_dims: int,
        dilation: list[int] | None = None,
    ) -> list[int]:
        if output_size is None:
            ret = self.output_padding
        else:
            has_batch_dim = input.dim() == num_spatial_dims + 2
            num_non_spatial_dims = 2 if has_batch_dim else 1
            if len(output_size) == num_non_spatial_dims + num_spatial_dims:
                output_size = output_size[num_non_spatial_dims:]
            if len(output_size) != num_spatial_dims:
                raise ValueError(
                    f"ConvTranspose{num_spatial_dims}D: for {input.dim()}D input, output_size must have "
                    f"{num_spatial_dims} or {num_non_spatial_dims + num_spatial_dims} elements (got {len(output_size)})"
                )

            min_sizes = torch.jit.annotate(list[int], [])
            max_sizes = torch.jit.annotate(list[int], [])
            for d in range(num_spatial_dims):
                dim_size = (
                    (input.size(d + num_non_spatial_dims) - 1) * stride[d]
                    - 2 * padding[d]
                    + (dilation[d] if dilation is not None else 1) * (kernel_size[d] - 1)
                    + 1
                )
                min_sizes.append(dim_size)
                max_sizes.append(min_sizes[d] + stride[d] - 1)

            for i in range(len(output_size)):
                size = output_size[i]
                min_size = min_sizes[i]
                max_size = max_sizes[i]
                if size < min_size or size > max_size:
                    raise ValueError(
                        f"requested an output size of {output_size}, but valid sizes range "
                        f"from {min_sizes} to {max_sizes} (for an input of {input.size()[2:]})"
                    )

            res = torch.jit.annotate(list[int], [])
            for d in range(num_spatial_dims):
                res.append(output_size[d] - min_sizes[d])

            ret = res
        return ret

    def forward(self, input, output_size=None):
        dtype = self.weight_g.dtype
        weight = (
            self.weight_g.float() * self.weight_v.float() / torch.norm(self.weight_v.float(), dim=(1, 2), keepdim=True)
        ).to(dtype)
        assert isinstance(self.padding, tuple)
        num_spatial_dims = 1
        output_padding = self._output_padding(
            input,
            output_size,
            self.stride,  # type: ignore[arg-type]
            self.padding,  # type: ignore[arg-type]
            self.kernel_size,  # type: ignore[arg-type]
            num_spatial_dims,
            self.dilation,  # type: ignore[arg-type]
        )
        return F.conv_transpose1d(
            input,
            weight,
            self.bias,
            self.stride,
            self.padding,
            output_padding,
            self.groups,
            self.dilation,
        )


class Snake(nn.Module):
    def __init__(self, channels, beta=False):
        super().__init__()
        if not beta:
            self.alpha = nn.Parameter(torch.ones(1, channels, 1))
            self.beta = None
        else:
            self.alpha = nn.Parameter(torch.ones(channels))
            self.beta = Parameter(torch.zeros(channels)) if beta else None

    def forward(self, x):
        alpha = self.alpha
        if len(alpha.shape) == 1:
            alpha = alpha.unsqueeze(0).unsqueeze(-1).exp()
        beta = self.alpha if self.beta is None else self.beta
        if len(beta.shape) == 1:
            beta = beta.unsqueeze(0).unsqueeze(-1).exp()
        x = x + (beta + 1e-9).reciprocal() * torch.sin(alpha * x).pow(2)
        return x


def kaiser_sinc_filter1d(cutoff, half_width, kernel_size):
    even = kernel_size % 2 == 0
    half_size = kernel_size // 2
    delta_f = 4 * half_width
    A = 2.285 * (half_size - 1) * math.pi * delta_f + 7.95
    if A > 50.0:
        beta = 0.1102 * (A - 8.7)
    elif A >= 21.0:
        beta = 0.5842 * (A - 21) ** 0.4 + 0.07886 * (A - 21.0)
    else:
        beta = 0.0
    window = torch.kaiser_window(kernel_size, beta=beta, periodic=False)
    if even:
        time = torch.arange(-half_size, half_size) + 0.5
    else:
        time = torch.arange(kernel_size) - half_size
    if cutoff == 0:
        filter_ = torch.zeros_like(time)
    else:
        filter_ = 2 * cutoff * window * torch.sinc(2 * cutoff * time)
        filter_ /= filter_.sum()
    return filter_.view(1, 1, kernel_size)


class LowPassFilter1d(nn.Module):
    def __init__(self, cutoff=0.25, half_width=0.3, stride: int = 2, kernel_size: int = 12):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.filter = torch.nn.Parameter(kaiser_sinc_filter1d(cutoff, half_width, kernel_size))

    def forward(self, x):
        x = F.pad(x, (self.kernel_size // 2 - 1, self.kernel_size // 2), mode="replicate")
        out = F.conv1d(x, self.filter.expand(x.shape[1], -1, -1), stride=self.stride, groups=x.shape[1])
        return out


class UpSample1d(nn.Module):
    def __init__(self, ratio=2, kernel_size=None):
        super().__init__()
        self.ratio = ratio
        self.kernel_size = int(6 * ratio // 2) * 2 if kernel_size is None else kernel_size
        self.stride = ratio
        self.pad = self.kernel_size // ratio - 1
        self.pad_left = self.pad * self.stride + (self.kernel_size - self.stride) // 2
        self.pad_right = self.pad * self.stride + (self.kernel_size - self.stride + 1) // 2
        filter_ = kaiser_sinc_filter1d(cutoff=0.5 / ratio, half_width=0.6 / ratio, kernel_size=self.kernel_size)
        self.filter = torch.nn.Parameter(filter_)

    def forward(self, x):
        _, C, _ = x.shape
        x = F.pad(x, (self.pad, self.pad), mode="replicate")
        x = self.ratio * F.conv_transpose1d(
            x, self.filter.expand(C, -1, -1).to(dtype=x.dtype, device=x.device), stride=self.stride, groups=C
        )
        x = x[..., self.pad_left : -self.pad_right]
        return x


class DownSample1d(nn.Module):
    def __init__(self, ratio=2, kernel_size=None):
        super().__init__()
        self.ratio = ratio
        self.kernel_size = int(6 * ratio // 2) * 2 if kernel_size is None else kernel_size
        self.lowpass = LowPassFilter1d(
            cutoff=0.5 / ratio, half_width=0.6 / ratio, stride=ratio, kernel_size=self.kernel_size
        )

    def forward(self, x):
        return self.lowpass(x)


class Activation1d(nn.Module):
    def __init__(
        self,
        activation,
        up_ratio: int = 2,
        down_ratio: int = 2,
        up_kernel_size: int = 12,
        down_kernel_size: int = 12,
    ):
        super().__init__()
        self.act = activation
        self.upsample = UpSample1d(up_ratio, up_kernel_size)
        self.downsample = DownSample1d(down_ratio, down_kernel_size)

    def forward(self, x):
        x = self.upsample(x)
        x = self.act(x)
        x = self.downsample(x)
        return x


class GeGluMlp(nn.Module):
    def __init__(self, in_features, hidden_features):
        super().__init__()
        self.norm = nn.LayerNorm(in_features)
        self.act = nn.GELU(approximate="tanh")
        self.w0 = nn.Linear(in_features, hidden_features)
        self.w1 = nn.Linear(in_features, hidden_features)
        self.w2 = nn.Linear(hidden_features, in_features)

    def forward(self, x):
        x = self.norm(x)
        x = self.act(self.w0(x)) * self.w1(x)
        x = self.w2(x)
        return x


class CausalAttention(nn.Module):
    """Causal multi-head attention through the interned ``attention/standard`` handle."""

    def __init__(self, in_dim, out_dim, num_heads):
        super().__init__()
        self.qkv = nn.Linear(in_dim, in_dim * 3, bias=False)
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.proj = nn.Linear(out_dim, out_dim)
        self.q_bias = WarpedTensor(torch.empty(in_dim))
        self.zero_k_bias = WarpedTensor(torch.empty(in_dim))
        self.v_bias = WarpedTensor(torch.empty(in_dim))
        _bind_minimax_attention(self, is_causal=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = q + self.q_bias(), k + self.zero_k_bias(), v + self.v_bias()
        batch, seq_len, _ = q.shape
        head_dim = q.shape[-1] // self.num_heads
        q = q.view(batch, seq_len, self.num_heads, head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.num_heads, head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.num_heads, head_dim).transpose(1, 2)
        x = _minimax_attention(self, q, k, v)
        x = torch.mean(x, dim=1)
        x = F.adaptive_avg_pool1d(x, self.out_dim)
        x = self.proj(x)
        return x


class AttnProjection(nn.Module):
    def __init__(self, in_dim, out_dim, num_heads, mlp_ratio=2):
        super().__init__()
        self.norm1 = nn.LayerNorm(in_dim)
        self.attn = CausalAttention(in_dim, out_dim, num_heads)
        self.proj = nn.Linear(in_dim, out_dim)
        self.norm3 = nn.LayerNorm(in_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        self.mlp = GeGluMlp(in_features=out_dim, hidden_features=out_dim * mlp_ratio)

    def forward(self, x):
        x = self.proj(self.norm3(x)) + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class ResidualUnit(nn.Module):
    def __init__(self, dim: int = 16, dilation: int = 1):
        super().__init__()
        pad = ((7 - 1) * dilation) // 2
        self.block = nn.Sequential(
            Snake(dim),
            WeightNormedConv1d(dim, dim, kernel_size=7, dilation=dilation, padding=pad),
            Snake(dim),
            WeightNormedConv1d(dim, dim, kernel_size=1),
        )

    def forward(self, x):
        y = self.block(x)
        pad = (x.shape[-1] - y.shape[-1]) // 2
        if pad > 0:
            x = x[..., pad:-pad]
        return x + y


class EncoderBlock(nn.Module):
    def __init__(self, dim: int = 16, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            ResidualUnit(dim // 2, dilation=1),
            ResidualUnit(dim // 2, dilation=3),
            ResidualUnit(dim // 2, dilation=9),
            Snake(dim // 2),
            WeightNormedConv1d(
                dim // 2,
                dim,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
        )

    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    def __init__(self, d_model: int = 64, strides: list | None = None, d_latent: int = 64):
        if strides is None:
            strides = [2, 4, 8, 8]
        super().__init__()
        blocks: list[nn.Module] = [WeightNormedConv1d(1, d_model, kernel_size=7, padding=3)]
        for stride in strides:
            d_model *= 2
            blocks += [EncoderBlock(d_model, stride=stride)]
        blocks += [
            Snake(d_model),
            WeightNormedConv1d(d_model, d_latent, kernel_size=3, padding=1),
        ]
        self.block = nn.Sequential(*blocks)

    def forward(self, x):
        return self.block(x)


class AMPBlock1(torch.nn.Module):
    def __init__(self, channels, kernel_size=3, dilation=(1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList(
            [
                WeightNormedConv1d(
                    channels, channels, kernel_size, stride=1, dilation=d, padding=int((kernel_size * d - d) / 2)
                )
                for d in dilation
            ]
        )
        self.convs2 = nn.ModuleList(
            [
                WeightNormedConv1d(
                    channels, channels, kernel_size, stride=1, dilation=1, padding=int((kernel_size - 1) / 2)
                )
                for _ in range(len(dilation))
            ]
        )
        self.activations = nn.ModuleList(
            [Activation1d(activation=Snake(channels, beta=True)) for _ in range(2 * len(dilation))]
        )

    def forward(self, x):
        acts1, acts2 = self.activations[::2], self.activations[1::2]
        for c1, c2, a1, a2 in zip(self.convs1, self.convs2, acts1, acts2):
            xt = a1(x)
            xt = c1(xt)
            xt = a2(xt)
            xt = c2(xt)
            x = xt + x
        return x


class BigVGAN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_pre = WeightNormedConv1d(2048, 1024, 7, 1, padding=3)
        self.ups = nn.ModuleList(
            [
                nn.ModuleList(
                    [WeightNormedConvTranspose1d(1024 // (2**i), 1024 // (2 ** (i + 1)), k, u, padding=(k - u) // 2)]
                )
                for i, (u, k) in enumerate(zip([5, 5, 2, 2, 2, 2, 2], [9, 9, 4, 4, 4, 4, 4]))
            ]
        )
        self.resblocks = nn.ModuleList()
        ch = 1024
        for i in range(7):
            ch = 1024 // (2 ** (i + 1))
            for k in [3, 7, 11]:
                self.resblocks.append(AMPBlock1(ch, k, (1, 3, 5)))
        self.activation_post = Activation1d(activation=Snake(ch, beta=True))
        self.conv_post = WeightNormedConv1d(ch, 1, 7, 1, padding=3, bias=False)

    def forward(self, x):
        x = self.conv_pre(x)
        for i, up in enumerate(self.ups):
            x = up[0](x)
            xs = self.resblocks[i * 3](x)
            for j in range(1, 3):
                xs += self.resblocks[i * 3 + j](x)
            x = xs / 3
        x = self.activation_post(x)
        x = self.conv_post(x)
        x = torch.clamp(x, min=-1.0, max=1.0)
        return x


_AUDIO_LATENTS_MEAN = [
    -0.020211687488382354,
    0.3876466479950502,
    -0.04398279799186767,
    -0.28591514936373,
    0.08179686214561671,
    -0.35782641352446604,
    0.040623809960919084,
    -0.01552534501956604,
    -0.223362481667332,
    0.1821006842509091,
    0.2941778783780663,
    -0.07901167601970885,
    -0.056815072777201,
    -0.3699028221860095,
    -0.31616315591624855,
    0.5905951377425391,
    -0.052139568068853864,
    0.013673160263486295,
    -0.03691647864630577,
    0.09732660653298163,
    -0.3394662328788498,
    -0.30685677538541667,
    -0.24504598907458763,
    -0.034698524462007344,
    0.02868032184767538,
    -0.21217779266454084,
    -0.1678263169941987,
    0.3221287889040614,
    -0.1223055851554907,
    0.4356604928128464,
    -0.0502599202236253,
    0.3979258376211797,
]
_AUDIO_LATENTS_STD = [
    1.6895524230479284,
    2.76263727217653,
    1.7945344281264435,
    1.6801681847309828,
    1.6390226546605453,
    2.7788298348882177,
    1.7659090095747236,
    1.6199757612137327,
    2.6336525640336896,
    1.8539356672817833,
    2.5056497896915633,
    1.811019237886178,
    1.9579657790720237,
    1.6685498243529284,
    1.4922469314453364,
    3.298670198067373,
    1.9491804496832168,
    1.8720003270431442,
    1.8334080103291832,
    1.6488070416529093,
    1.6176957696319716,
    1.9131449234774398,
    1.5695245398428617,
    1.6943659940415912,
    1.8318420762504692,
    1.5540637421583379,
    1.9344930328968526,
    1.599198216109855,
    1.718045989838149,
    1.6307219190837705,
    1.8661226051202384,
    1.5613768203168363,
]


class MiniMaxH3AudioVAE(nn.Module):
    def __init__(
        self,
        encoder_dim: int = 64,
        encoder_rates: List[int] | None = None,
        decoder_dim: int = 1024,
        decoder_rates: List[int] | None = None,
        sample_rate: int = 32000,
        vae_latent_channels: int = 32,
        attn_proj: bool = True,
        decoder_type: str = "bigvgan",
    ):
        del decoder_dim, decoder_type
        if decoder_rates is None:
            decoder_rates = [5, 5, 2, 2, 2, 2, 2]
        if encoder_rates is None:
            encoder_rates = [2, 4, 4, 5, 5]
        super().__init__()
        self.sample_rate = sample_rate
        self.attn_proj = attn_proj
        latent_dim = encoder_dim * (2 ** len(encoder_rates))
        self.hop_length = int(np.prod(encoder_rates))
        self.encoder = Encoder(encoder_dim, encoder_rates, latent_dim)
        self.mean_proj = nn.Conv1d(vae_latent_channels, vae_latent_channels, 1)
        self.logs_proj = nn.Conv1d(vae_latent_channels, vae_latent_channels, 1)
        self.dec_in_proj = nn.Conv1d(vae_latent_channels, latent_dim, 1)
        self.decoder = BigVGAN()
        self.pre_block = AttnProjection(latent_dim, vae_latent_channels, num_heads=8)

    def _latent_stats(self, device):
        mean = torch.tensor(_AUDIO_LATENTS_MEAN, device=device, dtype=torch.float32).view(1, -1, 1)
        std = torch.tensor(_AUDIO_LATENTS_STD, device=device, dtype=torch.float32).view(1, -1, 1)
        return mean, std

    def preprocess(self, audio_data):
        length = audio_data.shape[-1]
        right_pad = math.ceil(length / self.hop_length) * self.hop_length - length
        return nn.functional.pad(audio_data, (0, right_pad))

    def encode(self, audio_data: torch.Tensor) -> torch.Tensor:
        z = self.encoder(audio_data)
        if self.attn_proj:
            z = self.pre_block(z.transpose(1, 2)).transpose(1, 2)
        mean = self.mean_proj(z)
        return mean

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        z = self.dec_in_proj(z)
        return self.decoder(z)

    @torch.no_grad()
    def encode_audio(self, waveform: torch.Tensor, dtype=None) -> torch.Tensor:
        if waveform.dim() != 2:
            raise ValueError(f"expected waveform [C, L], got {list(waveform.shape)}")
        out_dtype = waveform.dtype
        audio_data = waveform.unsqueeze(1).to(dtype if dtype is not None else out_dtype)
        latent = self.encode(self.preprocess(audio_data))
        latent_channels = len(_AUDIO_LATENTS_MEAN)
        if latent.dim() != 3 or latent.shape[1] != latent_channels:
            raise ValueError(f"expected audio latent [C, {latent_channels}, T], got {list(latent.shape)}")
        mean, std = self._latent_stats(latent.device)
        return ((latent.to(torch.float32) - mean) / std).to(out_dtype)

    @torch.no_grad()
    def decode_audio(self, latents: torch.Tensor, dtype=None) -> torch.Tensor:
        mean, std = self._latent_stats(latents.device)
        z = (latents.to(latents.device, torch.float32) * std + mean).to(dtype if dtype is not None else latents.dtype)
        waveform = self.decode(z)
        return waveform.transpose(0, 1).to(latents.dtype)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.decode(z)


def _conversation_samples(conversation_list: list[Any]) -> list[list[ConversationItem]]:
    if not conversation_list:
        return []
    if isinstance(conversation_list[0], ConversationItem):
        return [list(conversation_list)]
    return conversation_list


class TrainingMixin(TrainingModuleMixin):
    config: MiniMaxH3AudioVaeConfig
    device: torch.device
    dtype: torch.dtype

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._conversation_carrier: Any = None
        self._audio_items: list[ConversationItem] = []

    @pre_forward("encode", "offline_encode")
    def encode_pre(
        self, conversation_list: Optional[list[list[ConversationItem]]] = None, **kwargs: Any
    ) -> Dict[str, Any]:
        del kwargs
        self._conversation_carrier = conversation_list
        self._audio_items = [
            item
            for item in iter_desired_items(conversation_list or [], types=["audio"])
            if not item.meta.get(AUDIO_LATENT_KEY)
        ]
        return {"waveforms": [item.value for item in self._audio_items]}

    @post_forward("encode", "offline_encode")
    def encode_post(self, audio_latents: list[torch.Tensor]) -> Dict[str, Any]:
        for item, latent in zip(self._audio_items, audio_latents):
            item.value = latent
            item.meta[AUDIO_LATENT_KEY] = True
            item.meta[LATENT_GEOMETRY_KEY] = (int(latent.shape[0]), int(latent.shape[2]))
        conversation = self._conversation_carrier
        self._conversation_carrier, self._audio_items = None, []
        return {"conversation_list": conversation}

    @pre_forward("online_process")
    def online_process_pre(
        self, conversation_list: Optional[list[list[ConversationItem]]] = None, **kwargs: Any
    ) -> Dict[str, Any]:
        del kwargs
        raw = sum(
            1
            for item in iter_desired_items(conversation_list or [], types=["audio"])
            if not item.meta.get(AUDIO_LATENT_KEY)
        )
        if raw:
            raise ValueError(
                f"minimax_h3_audio_vae.online_process got {raw} unencoded audio item(s). "
                "Run `train.training_task: offline_embedding` first."
            )
        return {}


class MiniMaxH3AudioVaeModule(TrainingMixin, BaseMixin, OfflineEncodingMixin, PretrainedOmniModule):
    """Frozen, cacheable MiniMax-H3 stereo Audio VAE."""

    config_class = MiniMaxH3AudioVaeConfig
    preprocessor_class = MiniMaxH3AudioVaePreprocessor
    # Keep frozen VAE weights in the root OmniModel FSDP unit: forward() calls
    # encode_audio/decode_audio over variable-length per-rank lists.
    _no_split_modules: list[str] = []
    _supports_sdpa = True
    _supports_flash_attn = True
    main_input_name = "waveforms"

    def _check_and_adjust_attn_implementation(self, attn_implementation, **kwargs):
        return attn_implementation

    def __init__(self, config: MiniMaxH3AudioVaeConfig) -> None:
        super().__init__(config)
        self.vae = MiniMaxH3AudioVAE(**(config.vae_kwargs or {}))
        self.post_init()

    def freeze_model(self) -> None:
        if self.config.freeze:
            self.requires_grad_(False)

    @torch.no_grad()
    def forward(
        self,
        waveforms: list[torch.Tensor] | None = None,
        decode_latent: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        del kwargs
        device = next(self.vae.parameters()).device
        dtype = next(self.vae.parameters()).dtype

        if decode_latent is not None:
            wav = self.vae.decode_audio(decode_latent.to(device=device, dtype=dtype), dtype=dtype)
            if wav.ndim == 3:
                wav = wav.squeeze(0)
            return {"decoded_audio": wav.float().cpu().contiguous()}

        latents: list[torch.Tensor] = []
        for wav in waveforms or []:
            w = torch.as_tensor(wav, dtype=torch.float32)
            if w.ndim == 1:
                w = w.unsqueeze(0)
            elif w.ndim == 3:
                w = w.squeeze(0)
            if w.shape[0] == 1:
                w = w.repeat(2, 1)
            lat = self.vae.encode_audio(w[:2].to(device=device, non_blocking=True), dtype=dtype)
            latents.append(lat.to(dtype))
        return {"audio_latents": latents}

    def encode(self, waveforms: list[torch.Tensor] | None = None, **kwargs: Any) -> Dict[str, Any]:
        return self.forward(waveforms=waveforms, **kwargs)

    def offline_encode(self, waveforms: list[torch.Tensor] | None = None, **kwargs: Any) -> Dict[str, Any]:
        return self.forward(waveforms=waveforms, **kwargs)

    def online_process(self, **kwargs: Any) -> Dict[str, Any]:
        del kwargs
        return {}

    @torch.no_grad()
    def encode_cond(
        self,
        conversation_list: list[Any] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """FSM endpoint: encode user reference audio items via ``self.forward``."""
        del generation_kwargs, kwargs
        if not conversation_list:
            return {"conversation_list": conversation_list}
        samples = _conversation_samples(conversation_list)
        if len(samples) != 1:
            raise ValueError(f"MiniMax-H3 inference encodes one sample, got {len(samples)}.")
        sample = samples[0]

        user_audios = [
            item
            for item in sample
            if item.role == "user"
            and item.type == "audio"
            and not item.is_dummy
            and not item.meta.get(AUDIO_LATENT_KEY)
        ]
        if user_audios:
            latents = self.forward(waveforms=[item.value for item in user_audios])["audio_latents"]
            for item, lat in zip(user_audios, latents):
                item.value = lat
                item.meta[AUDIO_LATENT_KEY] = True
                item.meta[LATENT_GEOMETRY_KEY] = (int(lat.shape[0]), int(lat.shape[2]))

        ref_audio_entries: list[dict[str, Any]] = []
        for item in sample:
            if item.role != "user" or item.type != "audio" or item.is_dummy or not item.meta.get(AUDIO_LATENT_KEY):
                continue
            ref_audio_entries.append(
                {
                    "ref_index": int(item.meta.get(REF_INDEX_KEY, len(ref_audio_entries))),
                    "kind": "video_audio" if item.meta.get(COND_KIND_KEY) == "ref_video_audio" else "audio",
                    "latent": item.value,
                }
            )
        result: dict[str, Any] = {"conversation_list": conversation_list}
        if ref_audio_entries:
            result["ref_audio_entries"] = ref_audio_entries
        return result

    @torch.no_grad()
    def decode_generated(
        self,
        generated_audio_latent: torch.Tensor | None = None,
        decoded_video_frames: torch.Tensor | None = None,
        decoded_video_meta: dict[str, Any] | None = None,
        conversation_list: list[Any] | None = None,
        generation_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """FSM endpoint: decode generated audio latent and mux onto generated video item when present."""
        del generation_kwargs, kwargs
        if generated_audio_latent is None:
            raise ValueError("minimax_h3_audio_vae.decode_generated requires generated_audio_latent in ctx.")
        waveform = self.forward(decode_latent=generated_audio_latent)["decoded_audio"]
        num_channels = int(waveform.shape[0]) if waveform.ndim == 2 else 1
        audio_meta = AudioMetadata(
            sampling_rate=int(self.config.sample_rate),
            num_samples=int(waveform.shape[-1]),
            num_channels=num_channels,
        )

        if decoded_video_frames is not None:
            merged_meta = dict(decoded_video_meta or {})
            merged_meta[AUDIO_METADATA_KEY] = audio_meta
            muxed = VideoInputs(video=decoded_video_frames, audio=waveform)
            if conversation_list:
                samples = _conversation_samples(conversation_list)
                assistant_videos = [item for item in samples[0] if item.role == "assistant" and item.type == "video"]
                if assistant_videos:
                    assistant_videos[-1].value = muxed
                    assistant_videos[-1].meta[AUDIO_METADATA_KEY] = audio_meta
            return {
                "conversation_list": conversation_list,
                "decoded_audio_waveform": waveform,
                "generated": {"type": "video", "value": muxed, "meta": merged_meta},
            }

        item = ConversationItem(type="audio", value=waveform, role="assistant", meta={AUDIO_METADATA_KEY: audio_meta})
        if conversation_list is None:
            conversation_list = [item]
        elif conversation_list and isinstance(conversation_list[0], ConversationItem):
            conversation_list.append(item)
        else:
            conversation_list[0].append(item)
        return {
            "conversation_list": conversation_list,
            "decoded_audio_waveform": waveform,
            "generated": {"type": "audio", "value": waveform, "meta": {AUDIO_METADATA_KEY: audio_meta}},
        }
