"""Differentiable operations on rows grouped by modality."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from veomni.ops import VeomniOp


@dataclass
class ForwardContext:
    perm: torch.Tensor
    inv_perm: torch.Tensor
    sizes: tuple[int, int, int]
    valid: int

    @classmethod
    def from_modality(cls, modality: torch.Tensor, valid: int, sizes: tuple[int, int, int] | None = None):
        """Group video, audio and text once. Preserve row order within each group."""
        if modality.ndim != 1 or modality.dtype not in (
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        ):
            raise ValueError("Expected a vector of integer modality IDs.")
        if sizes is not None and (
            len(sizes) != 3 or any(type(n) is not int or n < 0 for n in sizes) or sum(sizes) != modality.numel()
        ):
            raise ValueError("Expected video, audio and text counts including padding.")
        if modality.device.type == "cpu":
            if ((modality < 0) | (modality > 2)).any():
                raise ValueError("Expected video (0), audio (1) or text (2) modality IDs.")
            counts = tuple(torch.bincount(modality.long(), minlength=3).tolist())
            if sizes is not None and tuple(sizes) != counts:
                raise ValueError("modality_sizes does not match the input modality IDs.")
            sizes = counts
        elif sizes is None:
            raise ValueError("Pass modality_sizes from the collator to avoid synchronizing device token counts.")
        perm = modality.argsort(stable=True)
        return cls(perm, perm.argsort(), sizes, valid)


class GroupedLinear(nn.Module):
    """The checkpoint stacks modality weights along the output dimension."""

    def __init__(self, in_features: int, out_features: int, num_modality: int = 1, dtype=None):
        super().__init__()
        self.num_modality = num_modality
        self.weight = nn.Parameter(torch.empty(num_modality * out_features, in_features, dtype=dtype))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.weight, std=self.weight.shape[1] ** -0.5)

    def forward(self, x, sizes=None):
        x = x.to(self.weight.dtype)
        if self.num_modality == 1:
            return F.linear(x, self.weight)
        weights = self.weight.chunk(self.num_modality)
        return torch.cat([F.linear(part, w) for part, w in zip(x.split(sizes), weights, strict=True)])


def unweighted_norm(config):
    return VeomniOp("rms_norm", "unweighted", config.ops_config.rms_norm_implementation)


class RMSNorm(nn.Module):
    def __init__(self, config, dim: int, num_modality: int, out_dtype: torch.dtype | None = None):
        super().__init__()
        self.veomni_rms_norm = unweighted_norm(config)
        self.num_modality = num_modality
        self.out_dtype = out_dtype
        self.weight = nn.Parameter(torch.ones(num_modality * dim, dtype=torch.float32))

    def forward(self, x, sizes):
        normed = self.veomni_rms_norm(x.float(), eps=1e-6)
        weights = self.weight.float().chunk(self.num_modality)
        if self.num_modality == 1:
            result = normed * weights[0]
        else:
            result = torch.cat([part * w for part, w in zip(normed.split(sizes), weights, strict=True)])
        return result.to(self.out_dtype or x.dtype)
