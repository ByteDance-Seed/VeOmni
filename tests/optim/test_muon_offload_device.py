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

"""Device-path companion to ``test_muon_offload.py``.

The CPU file covers the update math, batch-budget invariants, and checkpoint
plumbing without an accelerator. This file covers on a real accelerator (CUDA
or Ascend NPU):

* the stream path: async H2D on ``_in_stream``, per-parameter events, async D2H
  on ``_out_stream``, pinned host buffers, and live free-memory budgeting;
* multi-batch streaming across batch boundaries with both ``nesterov=True``
  (immediate momentum release) and ``nesterov=False`` (deferred release);
* the checkpoint path: DTensor parameters on a one-rank device mesh, so
  ``state_dict`` exports through ``rewrap_dtensor_local``'s mismatched-device
  branch (a CPU local on an accelerator mesh) and round-trips through
  ``dcp.save``/``dcp.load``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard

from veomni.optim.muon import DistributedMuon
from veomni.utils.device import STREAM_DEVICE_TYPES, get_device_type


pytestmark = pytest.mark.skipif(get_device_type() == "cpu", reason="accelerator backend required")


_MUON_KWARGS = dict(
    lr=2e-2,
    momentum=0.95,
    weight_decay=0.05,
    ns_steps=5,
    ns_implementation="gram",
    adjust_lr_fn="match_rms_adamw",
)


@pytest.mark.parametrize("nesterov", [True, False])
def test_matches_resident_muon_on_accelerator(nesterov):
    torch.manual_seed(31)
    device_type = get_device_type()
    shapes = [(16, 12), (3, 10, 8)]

    ref_params = []
    off_params = []
    for shape in shapes:
        init = torch.randn(shape, device=device_type)
        ref_params.append(nn.Parameter(init.clone()))
        off_params.append(nn.Parameter(init.clone()))

    kwargs = {**_MUON_KWARGS, "nesterov": nesterov}
    ref_opt = DistributedMuon(ref_params, **kwargs)
    off_opt = DistributedMuon(off_params, state_offload=True, **kwargs)

    assert off_opt._use_streams == (device_type in STREAM_DEVICE_TYPES)
    assert off_opt._batch_budget_bytes(off_params) > 0

    for _ in range(5):
        for ref_p, off_p, shape in zip(ref_params, off_params, shapes):
            grad = torch.randn(shape, device=device_type)
            ref_p.grad = grad.clone()
            off_p.grad = grad.clone()
        ref_opt.step()
        off_opt.step()

        for ref_p, off_p in zip(ref_params, off_params):
            torch.testing.assert_close(off_p.detach(), ref_p.detach(), atol=1e-5, rtol=1e-5)

    assert not off_opt._swap_in_events
    for ref_p, off_p in zip(ref_params, off_params):
        assert off_opt._device_states[off_p]["momentum_buffer"].untyped_storage().nbytes() == 0
        torch.testing.assert_close(
            off_opt._host_states[off_p]["momentum_buffer"],
            ref_opt.state[ref_p]["momentum_buffer"].cpu(),
            atol=1e-5,
            rtol=1e-5,
        )


@pytest.mark.parametrize("nesterov", [True, False])
def test_multi_batch_streaming_on_accelerator(nesterov, monkeypatch):
    """Force one parameter per batch on real copy streams and verify parity."""
    torch.manual_seed(37)
    device_type = get_device_type()
    shape = (16, 12)
    num_params = 4

    ref_params = []
    off_params = []
    for _ in range(num_params):
        init = torch.randn(shape, device=device_type)
        ref_params.append(nn.Parameter(init.clone()))
        off_params.append(nn.Parameter(init.clone()))

    kwargs = {**_MUON_KWARGS, "nesterov": nesterov}
    ref_opt = DistributedMuon(ref_params, **kwargs)
    off_opt = DistributedMuon(off_params, state_offload=True, **kwargs)

    one_param_bytes = off_opt._param_bytes[off_params[0]]
    monkeypatch.setattr(off_opt, "_batch_budget_bytes", lambda *_args: one_param_bytes)

    batch_sizes: list[int] = []
    real_swap_batches = off_opt._swap_batches

    def _spy_batches(params):
        for batch in real_swap_batches(params):
            batch_sizes.append(len(batch))
            yield batch

    monkeypatch.setattr(off_opt, "_swap_batches", _spy_batches)

    for _ in range(3):
        batch_sizes.clear()
        for ref_p, off_p in zip(ref_params, off_params):
            grad = torch.randn(shape, device=device_type)
            ref_p.grad = grad.clone()
            off_p.grad = grad.clone()
        ref_opt.step()
        off_opt.step()

        assert batch_sizes == [1] * num_params
        for ref_p, off_p in zip(ref_params, off_params):
            torch.testing.assert_close(off_p.detach(), ref_p.detach(), atol=1e-5, rtol=1e-5)

    assert not off_opt._swap_in_events
    for ref_p, off_p in zip(ref_params, off_params):
        assert off_opt._device_states[off_p]["momentum_buffer"].untyped_storage().nbytes() == 0
        torch.testing.assert_close(
            off_opt._host_states[off_p]["momentum_buffer"],
            ref_opt.state[ref_p]["momentum_buffer"].cpu(),
            atol=1e-5,
            rtol=1e-5,
        )


def test_dcp_roundtrip_on_device_mesh(tmp_path):
    """DTensor parameters on a device mesh export CPU-backed state via
    ``rewrap_dtensor_local`` and round-trip through DCP bitwise-equal."""
    from veomni.checkpoint.dcp_checkpointer import OptimizerState

    device_type = get_device_type()
    owns_pg = not dist.is_initialized()
    if owns_pg:
        store = dist.FileStore(str(tmp_path / "store"), 1)
        dist.init_process_group(backend="gloo", store=store, rank=0, world_size=1)
    try:
        mesh = init_device_mesh(device_type, (1,))

        class _Tiny(nn.Module):
            def __init__(self, seed: int):
                super().__init__()
                torch.manual_seed(seed)
                self.weight = nn.Parameter(
                    DTensor.from_local(torch.randn(12, 8, device=device_type), mesh, [Shard(0)], run_check=False)
                )

        src_model = _Tiny(seed=41)
        src_opt = DistributedMuon(list(src_model.parameters()), state_offload=True, **_MUON_KWARGS)
        for _ in range(3):
            src_model.weight.grad = DTensor.from_local(
                torch.randn(12, 8, device=device_type), mesh, [Shard(0)], run_check=False
            )
            src_opt.step()

        parallel_state = SimpleNamespace(dp_mode="fsdp2")
        dcp.save(
            {"optimizer": OptimizerState(src_model, src_opt, parallel_state=parallel_state)},
            checkpoint_id=tmp_path,
        )

        param = src_model.weight
        holder = src_opt.state[param]["momentum_buffer"]
        assert isinstance(holder, DTensor)
        assert holder.to_local().device.type == "cpu"
        assert holder.to_local().data_ptr() == src_opt._host_states[param]["momentum_buffer"].data_ptr()

        dst_model = _Tiny(seed=99)
        dst_opt = DistributedMuon(list(dst_model.parameters()), state_offload=True, **_MUON_KWARGS)
        dcp.load(
            {"optimizer": OptimizerState(dst_model, dst_opt, parallel_state=parallel_state, load=True)},
            checkpoint_id=tmp_path,
        )

        torch.testing.assert_close(
            dst_opt._host_states[dst_model.weight]["momentum_buffer"],
            src_opt._host_states[param]["momentum_buffer"],
            atol=0.0,
            rtol=0.0,
        )
        assert dst_opt._device_states[dst_model.weight]["momentum_buffer"].untyped_storage().nbytes() == 0
    finally:
        if owns_pg and dist.is_initialized():
            dist.destroy_process_group()
