# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""BF16-facing container for DeepGEMM block-quantized FSDP parameters."""

import torch

from .....distributed.fsdp2.low_precision_weight import GatheredWeightView


class FP8ExpertWeight(GatheredWeightView):
    """Carry E4M3 payload and 128x128 dequantization scales without BF16 storage."""

    @staticmethod
    def __new__(cls, qdata, scale):
        result = torch.Tensor._make_wrapper_subclass(
            cls, qdata.shape, strides=qdata.stride(), device=qdata.device, dtype=torch.bfloat16
        )
        result.qdata = qdata
        result.scale = scale
        return result

    @classmethod
    def _wrap_clone(cls, weight):
        return cls(weight.qdata, weight.scale)
