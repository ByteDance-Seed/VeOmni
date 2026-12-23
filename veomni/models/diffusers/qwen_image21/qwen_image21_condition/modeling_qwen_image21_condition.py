"""Encode Qwen-Image 2.1 conditions or generate a manifest of the frozen component files."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shlex
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from diffusers import ConfigMixin, ModelMixin
from diffusers.configuration_utils import register_to_config
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor
from transformers.utils.hub import extract_commit_hash

from veomni.distributed.parallel_state import get_parallel_state
from veomni.models.modeling_base import VeOmniPreTrainedModel
from veomni.utils import logging
from veomni.utils.device import get_device_type

from ..layout import TOKENS_PER_SLOT, prompt_segments
from .configuration_qwen_image21_condition import QwenImage21ConditionModelConfig
from .processing_qwen_image21_condition import QwenImage21ConditionProcessor, as_list


logger = logging.get_logger(__name__)
MANIFEST_NAME = "qwen_image21_condition_manifest.json"
DEFAULT_SUBFOLDERS = ("processor", "text_encoder", "vae")


def snapshot_manifest(root, subfolders=DEFAULT_SUBFOLDERS, *, previous=None, metadata_only=False):
    """Record file digests once so later jobs can identify unchanged local checkpoints."""
    previous = previous or {}
    files = {}
    for name in subfolders:
        folder = root / name
        component = {}
        for path in folder.rglob("*"):
            if (
                path.suffix not in {".bin", ".safetensors", ".json", ".txt", ".model", ".jinja", ".tiktoken"}
                or not path.is_file()
            ):
                continue
            key = path.relative_to(root).as_posix()
            stat = path.stat()
            stamp = [stat.st_size, stat.st_mtime_ns]
            cached = previous.get(key)
            if cached and cached[:2] == stamp:
                component[key] = cached
            else:
                with path.open("rb") as stream:
                    component[key] = [*stamp, hashlib.file_digest(stream, "sha256").hexdigest()]
        # The documented thin copy has only vae/config.json and the manifest.
        prefix = folder.relative_to(root).as_posix() + "/"
        thin_vae = (
            name == subfolders[-1]
            and component.keys() == {prefix + "config.json"}
            and all(not (root / other).exists() for other in subfolders[:-1])
        )
        if metadata_only and (not folder.exists() or thin_vae):
            for key, entry in previous.items():
                if key.startswith(prefix):
                    component.setdefault(key, entry)
        if not component:
            raise ValueError(
                f"Missing Qwen-Image 2.1 condition files for {name}. Copy {MANIFEST_NAME} from the encoder snapshot for offline training."
            )
        files.update(component)
    return files


def condition_fingerprint(config, vae_config, commit, *, metadata_only):
    """Hash a shared local snapshot once, propagating failures to all ranks."""
    if commit is not None or not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
        return _condition_fingerprint(config, vae_config, commit, metadata_only=metadata_only)

    result = [None, None]
    if dist.get_rank() == 0:
        try:
            result[0] = _condition_fingerprint(config, vae_config, commit, metadata_only=metadata_only)
        except Exception as exc:
            # Let peers finish the collective even if a component is unreadable.
            result[1] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(result, src=0)
    fingerprint, error = result
    if error is not None:
        raise RuntimeError(f"Qwen-Image 2.1 condition fingerprint failed on rank 0: {error}")
    return fingerprint


def _condition_fingerprint(config, vae_config, commit, *, metadata_only):
    root = Path(config.base_model_path)
    subfolders = (config.processor_subfolder, config.text_encoder_subfolder, config.vae_subfolder)
    manifest = root / MANIFEST_NAME
    if config.force_rehash and commit is not None:
        raise ValueError("force_rehash requires a complete local snapshot outside the Hub cache.")
    stored = {}
    if not config.force_rehash and manifest.is_file():
        stored = json.loads(manifest.read_text(encoding="utf-8"))
    source = commit
    if source is None and stored.get("hub_commit"):
        # Only a thin offline copy can use a commit without checking local encoder files.
        vae_metadata = root / config.vae_subfolder / "config.json"
        if not metadata_only or any(
            path.is_file() and path != vae_metadata for name in subfolders for path in (root / name).rglob("*")
        ):
            raise ValueError(
                "A Hub commit manifest identifies a metadata-only copy. Generate a local condition manifest "
                "for this model directory before using its component files."
            )
        source = stored["hub_commit"]
    if source is None:
        previous = stored.get("files")
        if not previous and not config.force_rehash:
            command = ["python", "-m", __name__, str(root)]
            if subfolders != DEFAULT_SUBFOLDERS:
                command.extend(["--subfolders", *subfolders])
            logger.warning_once(
                "No cached Qwen-Image 2.1 component hashes found in %s. Rank 0 hashes the component files "
                "at every startup. To reuse the hashes, run `%s` once before launching the job.",
                root,
                shlex.join(command),
            )
        files = snapshot_manifest(root, subfolders, previous=previous, metadata_only=metadata_only)
        source = {name: entry[2] for name, entry in files.items()}
    identity = {
        "source": source,
        "subfolders": subfolders,
        "mean": vae_config["latents_mean"],
        "std": vae_config["latents_std"],
        "preprocessing": {
            key: getattr(config, key)
            for key in (
                "height",
                "width",
                "max_pixels",
                "enable_edit",
                "max_sequence_length",
                "text_encoder_dtype",
                "vae_dtype",
                "text_encoder_attn_implementation",
            )
        },
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# Single-frame encoder adapted from DiffSynth-Studio (Apache-2.0).
# Source: https://github.com/modelscope/DiffSynth-Studio/blob/08fdc0da8f41426885d9432e9007e6e460a4c30d/diffsynth/models/qwen_image_21_vae.py
# The decoder and tiling paths are omitted. Return raw moments for VeOmni caches.
def get_activation(name: str) -> nn.Module:
    if name == "silu":
        return nn.SiLU()
    raise ValueError(f"Unsupported activation: {name}")


class QwenImage21AvgDown3D(nn.Module):
    def __init__(self, in_channels, out_channels, factor_t, factor_s=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = self.factor_t * self.factor_s * self.factor_s

        assert in_channels * self.factor % out_channels == 0
        self.group_size = in_channels * self.factor // out_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
        pad = (0, 0, 0, 0, pad_t, 0)
        x = F.pad(x, pad)
        B, C, T, H, W = x.shape
        x = x.view(
            B,
            C,
            T // self.factor_t,
            self.factor_t,
            H // self.factor_s,
            self.factor_s,
            W // self.factor_s,
            self.factor_s,
        )
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        x = x.view(
            B,
            C * self.factor,
            T // self.factor_t,
            H // self.factor_s,
            W // self.factor_s,
        )
        x = x.view(
            B,
            self.out_channels,
            self.group_size,
            T // self.factor_t,
            H // self.factor_s,
            W // self.factor_s,
        )
        x = x.mean(dim=2)
        return x


class QwenImage21CausalConv3d(nn.Conv2d):
    """Single-frame spatial convolution with the released checkpoint layout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int | int | int],
        stride: int | tuple[int | int | int] = 1,
        padding: int | tuple[int | int | int] = 0,
    ) -> None:
        super().__init__(
            in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride, padding=padding
        )

        # Set up causal padding
        self._padding = (self.padding[1], self.padding[1], self.padding[0], self.padding[0])
        self.padding = (0, 0)

    def forward(self, x):
        padding = list(self._padding)
        x = x.squeeze(2)  # Remove the temporal dimension
        x = F.pad(x, padding)
        x = super().forward(x)
        x = x.unsqueeze(2)  # Add the temporal dimension back
        return x


class QwenImage21RMS_norm(nn.Module):
    r"""
    A custom RMS normalization layer.

    Args:
        dim (int): The number of dimensions to normalize over.
        channel_first (bool, optional): Whether the input tensor has channels as the first dimension.
            Default is True.
        images (bool, optional): Whether the input represents image data. Default is True.
        bias (bool, optional): Whether to include a learnable bias term. Default is False.
    """

    def __init__(self, dim: int, channel_first: bool = True, images: bool = True, bias: bool = False) -> None:
        super().__init__()
        broadcastable_dims = (1, 1, 1) if not images else (1, 1)
        shape = (dim, *broadcastable_dims) if channel_first else (dim,)

        self.channel_first = channel_first
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else 0.0

    def forward(self, x):
        needs_fp32_normalize = x.dtype in (torch.float16, torch.bfloat16) or any(
            t in str(x.dtype) for t in ("float4_", "float8_")
        )
        normalized = F.normalize(x.float() if needs_fp32_normalize else x, dim=(1 if self.channel_first else -1)).to(
            x.dtype
        )
        return normalized * self.scale * self.gamma + self.bias


class QwenImage21Resample(nn.Module):
    def __init__(self, dim, mode):
        super().__init__()
        self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=2))
        if mode == "downsample3d":
            # Present in the released encoder checkpoint; single images have no temporal history.
            self.time_conv = QwenImage21CausalConv3d(dim, dim, (1, 1), stride=(1, 1), padding=(0, 0))

    def forward(self, x):
        return self.resample(x.squeeze(2)).unsqueeze(2)


class QwenImage21ResidualBlock(nn.Module):
    r"""
    A custom residual block module.

    Args:
        in_dim (int): Number of input channels.
        out_dim (int): Number of output channels.
        dropout (float, optional): Dropout rate for the dropout layer. Default is 0.0.
        non_linearity (str, optional): Type of non-linearity to use. Default is "silu".
    """

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0, non_linearity: str = "silu") -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.nonlinearity = get_activation(non_linearity)

        # layers
        self.norm1 = QwenImage21RMS_norm(in_dim, images=False)
        self.conv1 = QwenImage21CausalConv3d(in_dim, out_dim, 3, padding=1)
        self.norm2 = QwenImage21RMS_norm(out_dim, images=False)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = QwenImage21CausalConv3d(out_dim, out_dim, 3, padding=1)
        self.conv_shortcut = QwenImage21CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(self, x):
        # Apply shortcut connection
        h = self.conv_shortcut(x)

        # First normalization and activation
        x = self.norm1(x)
        x = self.nonlinearity(x)

        x = self.conv1(x)

        # Second normalization and activation
        x = self.norm2(x)
        x = self.nonlinearity(x)

        # Dropout
        x = self.dropout(x)

        x = self.conv2(x)

        # Add residual connection
        return x + h


class QwenImage21AttentionBlock(nn.Module):
    r"""
    Causal self-attention with a single head.

    Args:
        dim (int): The number of channels in the input tensor.
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

        # layers
        self.norm = QwenImage21RMS_norm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        identity = x
        batch_size, channels, time, height, width = x.size()

        x = x.permute(0, 2, 1, 3, 4).reshape(batch_size * time, channels, height, width)
        x = self.norm(x)

        # compute query, key, value
        qkv = self.to_qkv(x)
        qkv = qkv.reshape(batch_size * time, 1, channels * 3, -1)
        qkv = qkv.permute(0, 1, 3, 2).contiguous()
        q, k, v = qkv.chunk(3, dim=-1)

        # apply attention
        x = F.scaled_dot_product_attention(q, k, v)

        x = x.squeeze(1).permute(0, 2, 1).reshape(batch_size * time, channels, height, width)

        # output projection
        x = self.proj(x)

        # Reshape back: [(b*t), c, h, w] -> [b, c, t, h, w]
        x = x.view(batch_size, time, channels, height, width)
        x = x.permute(0, 2, 1, 3, 4)

        return x + identity


class QwenImage21MidBlock(nn.Module):
    """
    Middle block for QwenVAE encoder and decoder.

    Args:
        dim (int): Number of input/output channels.
        dropout (float): Dropout rate.
        non_linearity (str): Type of non-linearity to use.
    """

    def __init__(self, dim: int, dropout: float = 0.0, non_linearity: str = "silu", num_layers: int = 1):
        super().__init__()
        self.dim = dim

        # Create the components
        resnets = [QwenImage21ResidualBlock(dim, dim, dropout, non_linearity)]
        attentions = []
        for _ in range(num_layers):
            attentions.append(QwenImage21AttentionBlock(dim))
            resnets.append(QwenImage21ResidualBlock(dim, dim, dropout, non_linearity))
        self.attentions = nn.ModuleList(attentions)
        self.resnets = nn.ModuleList(resnets)

        self.gradient_checkpointing = False

    def forward(self, x):
        # First residual block
        x = self.resnets[0](x)

        # Process through attention and residual blocks
        for attn, resnet in zip(self.attentions, self.resnets[1:]):
            if attn is not None:
                x = attn(x)

            x = resnet(x)

        return x


class QwenImage21ResidualDownBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout, num_res_blocks, temperal_downsample=False, down_flag=False):
        super().__init__()

        # Shortcut path with downsample
        self.avg_shortcut = QwenImage21AvgDown3D(
            in_dim,
            out_dim,
            factor_t=2 if temperal_downsample else 1,
            factor_s=2 if down_flag else 1,
        )

        # Main path with residual blocks and downsample
        resnets = []
        for _ in range(num_res_blocks):
            resnets.append(QwenImage21ResidualBlock(in_dim, out_dim, dropout))
            in_dim = out_dim
        self.resnets = nn.ModuleList(resnets)

        # Add the final downsample block
        if down_flag:
            mode = "downsample3d" if temperal_downsample else "downsample2d"
            self.downsampler = QwenImage21Resample(out_dim, mode=mode)
        else:
            self.downsampler = None

    def forward(self, x):
        shortcut = x
        for resnet in self.resnets:
            x = resnet(x)
        if self.downsampler is not None:
            x = self.downsampler(x)

        return x + self.avg_shortcut(shortcut)


class QwenImage21Encoder3d(nn.Module):
    r"""
    A 3D encoder module.

    Args:
        dim (int): The base number of channels in the first layer.
        z_dim (int): The dimensionality of the latent space.
        dim_mult (list of int): Multipliers for the number of channels in each block.
        num_res_blocks (int): Number of residual blocks in each block.
        attn_scales (list of float): Scales at which to apply attention mechanisms.
        temperal_downsample (list of bool): Whether to downsample temporally in each block.
        dropout (float): Dropout rate for the dropout layers.
        non_linearity (str): Type of non-linearity to use.
    """

    def __init__(
        self,
        in_channels: int = 3,
        dim=128,
        z_dim=4,
        dim_mult=(1, 2, 4, 4),
        num_res_blocks=2,
        attn_scales=(),
        temperal_downsample=(True, True, False),
        dropout=0.0,
        non_linearity: str = "silu",
        is_residual: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = dim_mult
        self.num_res_blocks = num_res_blocks
        self.attn_scales = attn_scales
        self.temperal_downsample = temperal_downsample
        self.nonlinearity = get_activation(non_linearity)

        # dimensions
        dims = [dim * u for u in (1, *dim_mult)]
        scale = 1.0

        # init block
        self.conv_in = QwenImage21CausalConv3d(in_channels, dims[0], 3, padding=1)

        # downsample blocks
        self.down_blocks = nn.ModuleList([])
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            # residual (+attention) blocks
            if is_residual:
                self.down_blocks.append(
                    QwenImage21ResidualDownBlock(
                        in_dim,
                        out_dim,
                        dropout,
                        num_res_blocks,
                        temperal_downsample=temperal_downsample[i] if i != len(dim_mult) - 1 else False,
                        down_flag=i != len(dim_mult) - 1,
                    )
                )
            else:
                for _ in range(num_res_blocks):
                    self.down_blocks.append(QwenImage21ResidualBlock(in_dim, out_dim, dropout))
                    if scale in attn_scales:
                        self.down_blocks.append(QwenImage21AttentionBlock(out_dim))
                    in_dim = out_dim

                # downsample block
                if i != len(dim_mult) - 1:
                    mode = "downsample3d" if temperal_downsample[i] else "downsample2d"
                    self.down_blocks.append(QwenImage21Resample(out_dim, mode=mode))
                    scale /= 2.0

        # middle blocks
        self.mid_block = QwenImage21MidBlock(out_dim, dropout, non_linearity, num_layers=1)

        # output blocks
        self.norm_out = QwenImage21RMS_norm(out_dim, images=False)
        self.conv_out = QwenImage21CausalConv3d(out_dim, z_dim, 3, padding=1)

        self.gradient_checkpointing = False

    def forward(self, x):
        x = self.conv_in(x)

        ## downsamples
        for layer in self.down_blocks:
            x = layer(x)

        ## middle
        x = self.mid_block(x)

        ## head
        x = self.norm_out(x)
        x = self.nonlinearity(x)
        x = self.conv_out(x)

        return x


def _patchify(x, patch_size):
    if patch_size == 1:
        return x

    if x.dim() != 5:
        raise ValueError(f"Invalid input shape: {x.shape}")
    # x shape: [batch_size, channels, frames, height, width]
    batch_size, channels, frames, height, width = x.shape

    # Ensure height and width are divisible by patch_size
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError(f"Height ({height}) and width ({width}) must be divisible by patch_size ({patch_size})")

    # Reshape to [batch_size, channels, frames, height//patch_size, patch_size, width//patch_size, patch_size]
    x = x.view(batch_size, channels, frames, height // patch_size, patch_size, width // patch_size, patch_size)

    # Rearrange to [batch_size, channels * patch_size * patch_size, frames, height//patch_size, width//patch_size]
    x = x.permute(0, 1, 6, 4, 2, 3, 5).contiguous()
    x = x.view(batch_size, channels * patch_size * patch_size, frames, height // patch_size, width // patch_size)

    return x


class QwenImage21VAEEncoder(ModelMixin, ConfigMixin):
    _keys_to_ignore_on_load_unexpected = [r"^decoder\.", r"^post_quant_conv\."]

    @register_to_config
    def __init__(
        self,
        base_dim=96,
        z_dim=64,
        dim_mult=(1, 2, 4, 8, 8),
        num_res_blocks=2,
        attn_scales=(),
        temperal_downsample=(False, True, True, True),
        dropout=0.0,
        is_residual=True,
        in_channels=4,
        patch_size=None,
    ):
        super().__init__()
        self.encoder = QwenImage21Encoder3d(
            in_channels=in_channels,
            dim=base_dim,
            z_dim=2 * z_dim,
            dim_mult=list(dim_mult),
            num_res_blocks=num_res_blocks,
            attn_scales=attn_scales,
            temperal_downsample=temperal_downsample,
            dropout=dropout,
            is_residual=is_residual,
        )
        self.quant_conv = QwenImage21CausalConv3d(2 * z_dim, 2 * z_dim, 1)

    def forward(self, pixels):
        if pixels.ndim != 5 or pixels.shape[2] != 1:
            raise ValueError("Expected a single RGBA frame per sample in BCHTW layout.")
        if self.config.patch_size is not None:
            pixels = _patchify(pixels, self.config.patch_size)
        return self.quant_conv(self.encoder(pixels))


_TRAINING_TIME_SCALE = 1000
QWEN_IMAGE21_CONDITION_VERSION = 3


def _build_training_schedule(steps):
    """Build the DiffSynth Qwen-Image Flow Matching grid in FP32."""
    sigmas = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32, device="cpu")[:-1]
    shift = math.exp(0.8)
    sigmas = shift / (shift + (1 / sigmas - 1))
    one_minus_sigma = 1 - sigmas
    sigmas = 1 - one_minus_sigma / (one_minus_sigma[-1] / (1 - 0.02))
    timesteps = sigmas * _TRAINING_TIME_SCALE
    curve = torch.exp(-2 * ((timesteps - _TRAINING_TIME_SCALE / 2) / _TRAINING_TIME_SCALE) ** 2)
    curve = curve - curve.min()
    weights = curve * (_TRAINING_TIME_SCALE / curve.sum())
    if steps != _TRAINING_TIME_SCALE:
        weights = weights * (steps / _TRAINING_TIME_SCALE)
        weights = weights + weights[1]
    return sigmas, timesteps, weights


def _batch_text_to_image(samples):
    """Stack matching target grids after sampling noise and timesteps in the original order."""
    grids = samples["img_shapes"]
    if len(grids) < 2 or any(grid != grids[0] for grid in grids[1:]):
        return samples

    contexts = samples["encoder_hidden_states"]
    lengths = [context.shape[1] for context in contexts]
    width = max(lengths)
    masks = samples["encoder_hidden_states_mask"]
    keep = None
    if min(lengths) != width or any(mask is not None for mask in masks):
        keep = torch.cat(
            [
                F.pad(
                    mask.bool() if mask is not None else context.new_ones((1, size), dtype=torch.bool),
                    (0, width - size),
                    value=False,
                )
                for context, size, mask in zip(contexts, lengths, masks, strict=True)
            ]
        )
    return {
        **samples,
        "hidden_states": torch.cat(samples["hidden_states"]),
        "timestep": torch.cat(samples["timestep"]),
        "training_target": torch.cat(samples["training_target"]),
        "loss_weight": torch.stack(samples["loss_weight"]),
        "encoder_hidden_states": torch.cat(
            [
                F.pad(context, (0, 0, 0, width - size)) if size < width else context
                for context, size in zip(contexts, lengths, strict=True)
            ]
        ),
        "encoder_hidden_states_mask": keep,
        "img_mask": np.repeat(samples["img_mask"][lengths.index(width)], len(grids), axis=0),
        "prompt_lengths": lengths,
    }


class QwenImage21ConditionModel(VeOmniPreTrainedModel):
    """Frozen Qwen3-VL/RGBA VAE encoding and flow-matching input construction."""

    config_class = QwenImage21ConditionModelConfig
    supports_gradient_checkpointing = False

    def _check_and_adjust_attn_implementation(self, attn_implementation, **kwargs):
        return attn_implementation

    def __init__(self, config: QwenImage21ConditionModelConfig, meta_init=False, **kwargs):
        super().__init__(config, **kwargs)
        self.processor = None
        self.preprocessor = None
        self.text_encoder = None
        self.vae = None
        parallel = get_parallel_state()
        self._sp_size = parallel.sp_size
        self._dp_enabled = parallel.dp_enabled
        seed = (config.seed or 0) + parallel.dp_rank
        self.generator = torch.Generator(device=get_device_type()).manual_seed(seed)
        self.timestep_generator = torch.Generator(device="cpu").manual_seed(seed)
        base = config.base_model_path
        self._sigmas, self._timesteps, self._loss_weights = _build_training_schedule(config.num_train_timesteps)
        hub = dict(getattr(config, "_component_hub_kwargs", {}))
        self.vae_config, revision = QwenImage21VAEEncoder.load_config(
            base, subfolder=config.vae_subfolder, return_commit_hash=True, **hub
        )
        if self.vae_config.get("scale_factor_spatial", 16) != 16 or self.vae_config["z_dim"] != 64:
            raise ValueError("Qwen-Image 2.1 requires a 64-channel VAE with spatial compression factor 16.")
        self.condition_fingerprint = condition_fingerprint(config, self.vae_config, revision, metadata_only=meta_init)
        self._latent_stats = {}
        if meta_init:
            return
        if revision:
            hub["revision"] = revision
        self.processor = Qwen3VLProcessor.from_pretrained(base, subfolder=config.processor_subfolder, **hub)
        self.text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
            base,
            subfolder=config.text_encoder_subfolder,
            **hub,
            dtype=getattr(torch, config.text_encoder_dtype),
            attn_implementation=config.text_encoder_attn_implementation,
        ).eval()
        self.vae, loading_info = QwenImage21VAEEncoder.from_pretrained(
            base,
            subfolder=config.vae_subfolder,
            **hub,
            torch_dtype=getattr(torch, config.vae_dtype),
            output_loading_info=True,
        )
        if any(loading_info.values()):
            raise ValueError(f"Incompatible Qwen-Image 2.1 VAE encoder checkpoint: {loading_info}")
        self.vae.eval()
        self.requires_grad_(False)
        self.preprocessor = QwenImage21ConditionProcessor(config, self.processor)

    def rng_state_dict(self):
        return {
            "generator": self.generator.get_state(),
            "timestep_generator": self.timestep_generator.get_state(),
            "sp_size": self._sp_size,
        }

    def load_rng_state_dict(self, state):
        # Older Qwen-Image 2.1 checkpoints were written without sequence parallelism.
        if state.get("sp_size", 1) != self._sp_size:
            raise ValueError(
                "Qwen-Image 2.1 cannot resume with a different sequence-parallel group size. "
                "Start a new run from the exported model weights when changing the SP group size."
            )
        self.generator.set_state(state["generator"].cpu())
        if "timestep_generator" in state:
            self.timestep_generator.set_state(state["timestep_generator"].cpu())

    def _encode_prompt(self, prompt, references, reference_shapes):
        model_inputs, positions, image_mask = self.preprocessor.prepare_prompt(prompt, references, reference_shapes)
        model_inputs = model_inputs.to(self.text_encoder.device)
        encoder_inputs = {"input_ids": model_inputs.input_ids, "attention_mask": model_inputs.attention_mask}
        if references:
            encoder_inputs.update(pixel_values=model_inputs.pixel_values, image_grid_thw=model_inputs.image_grid_thw)
        if "mm_token_type_ids" in model_inputs:
            encoder_inputs["mm_token_type_ids"] = model_inputs.mm_token_type_ids

        # The checkpoint consumes pre-norm features. Capture them directly from
        # Qwen3-VL's backbone and skip the language modeling head and KV cache.
        backbone = self.text_encoder.model
        hidden_states = None

        def capture_pre_norm(_module, args):
            nonlocal hidden_states
            hidden_states = args[0]

        with backbone.language_model.norm.register_forward_pre_hook(capture_pre_norm):
            backbone(**encoder_inputs, use_cache=False)
        embeddings = hidden_states.index_select(1, positions.to(hidden_states.device))
        return embeddings, image_mask

    def _encode_image(self, image):
        pixels = torch.from_numpy(np.array(image, dtype=np.float32)).to(device=self.vae.device, dtype=self.vae.dtype)
        # Scale in the VAE compute dtype, matching DiffSynth's preprocessing order.
        pixels = (pixels * (2 / 255) + (-1)).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)
        moments = self.vae(pixels)
        return moments, (1, *moments.shape[-2:])

    @torch.no_grad()
    def get_condition(self, inputs, images, outputs=None, **kwargs) -> dict[str, Any]:
        if self.vae is None:
            raise RuntimeError("Offline training cannot encode raw inputs; run offline_embedding first.")
        condition = {
            key: []
            for key in (
                "condition_version",
                "condition_fingerprint",
                "latents",
                "encoder_hidden_states",
                "encoder_hidden_states_mask",
                "img_mask",
                "img_shapes",
                "edit_latents",
                "edit_img_shapes",
            )
        }
        # Per-sample encoding handles different reference layouts without mixing masks.
        for prompt, references, target in self.preprocessor.prepare_samples(inputs, outputs, images):
            reference_params, reference_shapes = [], []
            for image in references:
                params, shape = self._encode_image(image)
                reference_params.append(params)
                reference_shapes.append(shape)
            embeddings, image_mask = self._encode_prompt(prompt, references, reference_shapes)
            if self.config.max_sequence_length is not None and embeddings.shape[1] > self.config.max_sequence_length:
                raise ValueError(
                    f"Encoded prompt length {embeddings.shape[1]} exceeds max_sequence_length="
                    f"{self.config.max_sequence_length}; increase the limit. Image slots cannot be truncated."
                )
            target_params, target_shape = self._encode_image(target)
            condition["condition_version"].append(QWEN_IMAGE21_CONDITION_VERSION)
            condition["condition_fingerprint"].append(self.condition_fingerprint)
            condition["latents"].append(target_params)
            condition["encoder_hidden_states"].append(embeddings)
            # Each encoder call removes padding from one sample.
            condition["encoder_hidden_states_mask"].append(None)
            # Keep prompt layout on the host when DiTTrainer moves cached tensors to the accelerator.
            condition["img_mask"].append(image_mask.numpy())
            condition["img_shapes"].append([target_shape])
            condition["edit_latents"].append(reference_params)
            condition["edit_img_shapes"].append(reference_shapes)
        return condition

    def _pack_posterior(self, parameters):
        if parameters.ndim != 5 or parameters.shape[:3] != (1, 128, 1):
            raise ValueError("Qwen-Image 2.1 cache requires raw VAE posterior parameters [1, 128, 1, H, W].")
        if any(size % 2 for size in parameters.shape[-2:]):
            raise ValueError("Latent height and width must be even to match Qwen3-VL image slots.")
        # The official reference-image encoding uses the posterior mode. Use the
        # same deterministic convention for targets; randomness belongs to FM noise/t.
        latent = parameters[:, :64].to(self.generator.device)
        key = (latent.device, latent.dtype)
        if key not in self._latent_stats:
            stats = torch.tensor(
                [self.vae_config["latents_mean"], self.vae_config["latents_std"]], dtype=torch.float32, device="cpu"
            )
            self._latent_stats[key] = stats.to(latent).view(2, 1, 64, 1, 1, 1).unbind()
        mean, std = self._latent_stats[key]
        latent = (latent - mean) / std
        return latent.flatten(2).transpose(1, 2), (1, parameters.shape[-2], parameters.shape[-1])

    def _sample_training_inputs(self, target, target_shape):
        _, height, width = target_shape
        latent = target.transpose(1, 2).unflatten(2, (height, width))
        index = torch.randint(len(self._timesteps), (1,), device="cpu", generator=self.timestep_generator)
        timestep = self._timesteps[index].to(torch.bfloat16)
        # DiffSynth looks up sigma and the loss weight after rounding the raw time to BF16.
        nearest = (self._timesteps - timestep).abs().argmin()
        sigma = self._sigmas[nearest]
        noise = torch.empty_like(latent).normal_(generator=self.generator)
        noisy_latent = (1 - sigma) * latent + sigma * noise
        velocity = noise - latent
        return (
            noisy_latent.flatten(2).transpose(1, 2),
            velocity.flatten(2).transpose(1, 2),
            timestep.to(latent.device) / _TRAINING_TIME_SCALE,
            self._loss_weights[nearest],
        )

    @torch.no_grad()
    def process_condition(
        self,
        latents,
        encoder_hidden_states,
        img_shapes,
        img_mask,
        encoder_hidden_states_mask=None,
        edit_latents=None,
        edit_img_shapes=None,
        condition_version=None,
        condition_fingerprint=None,
        **kwargs,
    ):
        latents = as_list(latents)
        count = len(latents)
        versions = as_list(condition_version)
        if len(versions) != count or any(version not in (2, QWEN_IMAGE21_CONDITION_VERSION) for version in versions):
            raise ValueError("Incompatible Qwen-Image 2.1 condition cache. Regenerate it with offline_embedding.")
        if as_list(condition_fingerprint) != [self.condition_fingerprint] * count:
            raise ValueError(
                "Qwen-Image 2.1 cache encoder or preprocessing mismatch. Regenerate it with offline_embedding."
            )
        fields = [
            as_list(encoder_hidden_states),
            as_list(img_shapes),
            as_list(img_mask),
            as_list(encoder_hidden_states_mask, count),
            as_list(edit_latents, count),
            as_list(edit_img_shapes, count),
        ]
        if not count or any(len(field) != count for field in fields):
            raise ValueError("Every Qwen-Image 2.1 cache field must have the same nonzero sample count.")
        result = {
            key: []
            for key in (
                "hidden_states",
                "timestep",
                "encoder_hidden_states",
                "encoder_hidden_states_mask",
                "img_shapes",
                "img_mask",
                "training_target",
                "latents",
                "loss_weight",
            )
        }
        for parameters, context, shapes, image_mask, context_mask, refs, ref_shapes in zip(latents, *fields):
            target, target_shape = self._pack_posterior(parameters)
            if [tuple(shape) for shape in shapes] != [target_shape]:
                raise ValueError("Cached target img_shapes does not match its VAE posterior grid.")
            if context.ndim != 3 or context.shape[0] != 1 or image_mask.shape != context.shape[:2]:
                raise ValueError("Cached prompt embeddings/mask must have shape [1, S, D] / [1, S].")
            if context_mask is not None and context_mask.shape != context.shape[:2]:
                raise ValueError("Cached encoder_hidden_states_mask must match the prompt length.")
            refs, ref_shapes = refs or [], ref_shapes or []
            if len(refs) != len(ref_shapes) or self.config.enable_edit != bool(refs):
                raise ValueError("Cached reference images must match edit_img_shapes and enable_edit.")
            packed_refs = []
            for params, shape in zip(refs, ref_shapes):
                packed, actual_shape = self._pack_posterior(params)
                if tuple(shape) != actual_shape:
                    raise ValueError("Cached reference grid does not match its VAE posterior.")
                packed_refs.append(packed)
            if torch.is_tensor(image_mask):  # Legacy version 2 cache.
                image_mask = image_mask.to(device="cpu", dtype=torch.bool).numpy()
            prompt_segments(image_mask[0].tolist(), ref_shapes)
            noisy_target, velocity, timestep, weight = self._sample_training_inputs(target, target_shape)
            result["loss_weight"].append(weight)
            result["hidden_states"].append(
                torch.cat([*packed_refs, noisy_target], dim=1) if packed_refs else noisy_target
            )
            result["training_target"].append(velocity)
            result["latents"].append(target)
            result["timestep"].append(timestep)
            result["encoder_hidden_states"].append(context.to(target.device))
            result["encoder_hidden_states_mask"].append(
                None if context_mask is None else context_mask.to(target.device)
            )
            result["img_shapes"].append([*[tuple(shape) for shape in ref_shapes], target_shape])
            # FSDP moves tensor arguments to its compute device, so keep the full layout on the host.
            target_slots = np.ones((1, math.prod(target_shape) // TOKENS_PER_SLOT), dtype=np.bool_)
            result["img_mask"].append(np.concatenate((image_mask, target_slots), axis=1))
        # A rank-local decision on dynamic grids could desynchronize FSDP block calls.
        if not self.config.enable_edit and (self.config.height is not None or not self._dp_enabled):
            return _batch_text_to_image(result)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--output", type=Path, help="Defaults to the condition manifest in the snapshot directory.")
    parser.add_argument("--subfolders", nargs="+", default=DEFAULT_SUBFOLDERS)
    args = parser.parse_args()
    commit = extract_commit_hash(str(args.snapshot.absolute() / "model_index.json"), None)
    revisions = {"hub_commit": commit} if commit else {"files": snapshot_manifest(args.snapshot, args.subfolders)}
    destination = args.output or args.snapshot / MANIFEST_NAME
    destination.write_text(json.dumps(revisions, indent=2, sort_keys=True) + "\n", encoding="utf-8")
