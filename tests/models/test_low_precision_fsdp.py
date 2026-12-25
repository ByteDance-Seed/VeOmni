# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Exercise low-precision FSDP2 AllGather transport.

Two layers live here: the model-facing wiring (which projections a resolved
``torchao`` row selects, and how shared weights are rejected) and the
two-GPU Qwen3 training/checkpoint round trip. The raw transport contract itself
belongs to ``tests/ops/linear/test_low_precision_all_gather.py``.
"""

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from scripts.ci.accelerator.launch_plan import LaunchSpec, runner_device_count
from tests.models.compare import eager_ops_config
from tests.models.test_qat_fsdp import _master_snapshot, _optimizer_snapshot
from tests.models.tiny_configs import tiny_llama_config
from tests.tools.launch_utils import torchrun
from tests.tools.training_utils import make_eager_ops_config
from veomni.utils.device import IS_CUDA_AVAILABLE, get_device_type, get_gpu_compute_capability


_LAUNCH = LaunchSpec(nproc=2)
_SELECTED = {
    f"model.layers.0.{site}.weight" for site in ("self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
}


def _build(path, rows, *, gather, enable_gradient_checkpointing, resume=False):
    from torch.distributed.fsdp import FSDPModule

    from veomni.arguments import MixedPrecisionConfig
    from veomni.distributed.torch_parallelize import build_parallelize_model
    from veomni.models import build_config, build_foundation_model

    model = build_foundation_model(
        build_config(str(path)),
        init_device="meta",
        torch_dtype="float32",
        ops_implementation=make_eager_ops_config(**rows),
    )
    model = build_parallelize_model(
        model,
        weights_path=str(path),
        init_device="meta",
        enable_reshard_after_forward=True,
        mixed_precision=MixedPrecisionConfig(param_dtype="bfloat16", reduce_dtype="float32"),
        enable_gradient_checkpointing=enable_gradient_checkpointing,
        enable_reentrant=False,
        broadcast_model_weights_from_rank0=True,
        should_skip_hf_weight_load=resume,
        low_precision_all_gather=[rows["gated_mlp_implementation"]["kwargs"]["dtype"]] if gather else [],
    ).train()
    names = {id(param): name for name, param in model.named_parameters()}
    hooked = set()
    for module in model.modules():
        if isinstance(module, FSDPModule) and (group := module._get_fsdp_state()._fsdp_param_group):
            for param in group.fsdp_params:
                local = param._sharded_local_tensor
                name = names[id(param.sharded_param)]
                assert type(local) is torch.Tensor and local.dtype == torch.float32, name
                if hasattr(local, "fsdp_pre_all_gather"):
                    assert hasattr(local, "fsdp_post_all_gather"), name
                    hooked.add(name)
    assert hooked == (_SELECTED if gather else set())
    return model, torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)


def _step(model, optimizer, step, *, inspect_payload=False, emulated=False, verify_reshard=False):
    from torch.distributed.fsdp import FSDPModule
    from torchao.float8.float8_training_tensor import Float8TrainingTensor

    from veomni.distributed.fsdp2.low_precision_weight import MXFP8GatheredWeight
    from veomni.ops.torchao import _quantize_mxfp8

    seen = set()
    hooks = []
    if inspect_payload:
        # The ordinary FSDP mixed-precision path casts each FP32 master to BF16 before quantization.
        # Compare with quantization of the full matrix, including rows from both ranks.
        expected = {
            name: param.full_tensor().detach().bfloat16()
            for name, param in model.named_parameters()
            if name in _SELECTED
        }

        def check_payload(_module, _args):
            for name in expected.keys() - seen:
                weight = model.get_parameter(name)
                if isinstance(weight, Float8TrainingTensor):
                    from torchao.float8.float8_utils import tensor_to_scale, to_fp8_saturated

                    master = expected[name]
                    ref = tensor_to_scale(master, torch.float8_e4m3fn)
                    assert torch.equal(weight._scale, ref)
                    assert torch.equal(
                        weight._data.view(torch.uint8),
                        to_fp8_saturated(master.float() * ref, torch.float8_e4m3fn).view(torch.uint8),
                    )
                    seen.add(name)
                    continue
                if not isinstance(weight, MXFP8GatheredWeight):
                    continue
                for transposed in (False, True):
                    master = expected[name]
                    reference = _quantize_mxfp8(master.t() if transposed else master, emulated=emulated)
                    actual = weight.mx(transposed=transposed, emulated=emulated)
                    for field in ("qdata", "scale"):
                        assert torch.equal(
                            getattr(actual, field).view(torch.uint8), getattr(reference, field).view(torch.uint8)
                        ), (name, field, transposed)
                seen.add(name)

        layer = model.model.layers[0]
        hooks = [
            layer.self_attn.register_forward_pre_hook(check_payload),
            layer.mlp.register_forward_pre_hook(check_payload),
        ]

    generator = torch.Generator().manual_seed(1100 + 10 * step + dist.get_rank())
    tokens = torch.randint(0, model.config.vocab_size, (1, 17 + 14 * step), generator=generator).to(get_device_type())
    try:
        loss = model(
            input_ids=tokens,
            position_ids=torch.arange(tokens.shape[1], device=tokens.device)[None],
            labels=tokens,
            use_cache=False,
        ).loss
        assert torch.isfinite(loss)
        if verify_reshard:
            # Without gradient checkpointing, forward saved the gathered weight
            # for backward and reshard_after_forward must free its buffers before
            # backward re-unshards them in place.
            layer = model.model.layers[0]
            assert isinstance(layer, FSDPModule)
            resharded = 0
            for fsdp_param in layer._get_fsdp_state()._fsdp_param_group.fsdp_params:
                unsharded = getattr(fsdp_param, "_unsharded_param", None)
                if isinstance(unsharded, Float8TrainingTensor):
                    assert unsharded._data.untyped_storage().nbytes() == 0
                    assert unsharded._scale.untyped_storage().nbytes() == 0
                    resharded += 1
                elif isinstance(unsharded, MXFP8GatheredWeight):
                    assert all(t.untyped_storage().nbytes() == 0 for t in unsharded.payload)
                    resharded += 1
            assert resharded == len(_SELECTED)
        loss.backward()
    finally:
        for hook in hooks:
            hook.remove()
    if inspect_payload:
        assert seen == _SELECTED
    grads = {name: param.grad.to_local().detach().cpu().clone() for name, param in model.named_parameters()}
    assert all(grad.dtype == torch.float32 and grad.isfinite().all() for grad in grads.values())
    assert all(torch.count_nonzero(grads[name]) > 0 for name in _SELECTED)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return loss.detach().cpu(), grads


def _worker(root, emulated, dtype):
    from transformers import Qwen3Config

    from veomni.arguments import AcceleratorConfig, FSDPConfig
    from veomni.checkpoint.dcp_checkpointer import DistributedCheckpointer
    from veomni.distributed.parallel_state import clear_parallel_state, init_parallel_state_from_config
    from veomni.models import build_foundation_model
    from veomni.utils.save_safetensor_utils import save_hf_safetensor

    selection = {"name": "torchao", "kwargs": {"dtype": dtype, "emulated": emulated}}
    if dtype == "fp8":
        selection["kwargs"]["recipe"] = "tensorwise"
    rows = {
        "linear_implementation": {"name": "eager", "overrides": [{"site": r"layers\.0\.v_proj", **selection}]},
        "gated_mlp_implementation": selection,
    }
    assert dist.get_backend() == dist.Backend.NCCL
    root = Path(root)
    base, dcp, hf = root / "base", root / "dcp", root / "hf"
    exact = {"rtol": 0, "atol": 0}
    init_parallel_state_from_config(AcceleratorConfig(fsdp_config=FSDPConfig(fsdp_mode="fsdp2")), name="base")
    try:
        if dist.get_rank() == 0:
            torch.manual_seed(42)
            config = Qwen3Config(
                architectures=["Qwen3ForCausalLM"],
                vocab_size=128,
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=32,
                attention_dropout=0.0,
                tie_word_embeddings=False,
                use_cache=False,
            )
            config.ops_implementation = rows
            source = build_foundation_model(
                config, init_device="cpu", torch_dtype="float32", ops_implementation=make_eager_ops_config(**rows)
            )
            source.save_pretrained(base)
        dist.barrier()

        # Non-checkpointing lifecycle: forward saves the gathered weight, post-forward
        # reshard frees its storage, and backward re-unshards it in place.
        model, optimizer = _build(base, rows, gather=True, enable_gradient_checkpointing=False)
        ordinary, ordinary_optimizer = _build(base, rows, gather=False, enable_gradient_checkpointing=False)
        initial = _master_snapshot(model)
        torch.testing.assert_close(initial, _master_snapshot(ordinary), **exact)
        for step in range(2):
            result = _step(model, optimizer, step, inspect_payload=True, emulated=emulated, verify_reshard=True)
            torch.testing.assert_close(result, _step(ordinary, ordinary_optimizer, step), **exact)
            updated = _master_snapshot(model)
            torch.testing.assert_close(updated, _master_snapshot(ordinary), **exact)
            if step == 0:
                assert all(not torch.equal(updated[name], initial[name]) for name in _SELECTED)
                DistributedCheckpointer.save(str(dcp), {"model": model, "optimizer": optimizer})

        expected = _master_snapshot(model)
        resumed, resumed_optimizer = _build(base, rows, gather=True, enable_gradient_checkpointing=False, resume=True)
        DistributedCheckpointer.load(str(dcp), {"model": resumed, "optimizer": resumed_optimizer})
        torch.testing.assert_close(
            _step(resumed, resumed_optimizer, 1, inspect_payload=True, emulated=emulated, verify_reshard=True),
            result,
            **exact,
        )
        torch.testing.assert_close(_master_snapshot(resumed), expected, **exact)
        torch.testing.assert_close(
            _optimizer_snapshot(resumed, resumed_optimizer), _optimizer_snapshot(model, optimizer), **exact
        )
        save_hf_safetensor(
            save_hf_safetensor_path=str(hf), ckpt_manager="dcp", model=resumed, model_assets=[resumed.config]
        )
        reloaded, _ = _build(hf, rows, gather=True, enable_gradient_checkpointing=False)
        torch.testing.assert_close(
            _master_snapshot(reloaded), {n: t.bfloat16().float() for n, t in expected.items()}, **exact
        )

        # Gradient-checkpointing lifecycle: recomputation unshards during backward.
        ckpt_model, ckpt_optimizer = _build(base, rows, gather=True, enable_gradient_checkpointing=True)
        ckpt_ordinary, ckpt_ordinary_optimizer = _build(base, rows, gather=False, enable_gradient_checkpointing=True)
        for step in range(2):
            ckpt_result = _step(ckpt_model, ckpt_optimizer, step, inspect_payload=True, emulated=emulated)
            torch.testing.assert_close(ckpt_result, _step(ckpt_ordinary, ckpt_ordinary_optimizer, step), **exact)
            torch.testing.assert_close(_master_snapshot(ckpt_model), _master_snapshot(ckpt_ordinary), **exact)
    finally:
        clear_parallel_state()


@pytest.mark.launch_plan(provider=_LAUNCH)
@pytest.mark.parametrize("emulated", [True, False], ids=["emulated", "native"])
@pytest.mark.parametrize("dtype", ["mxfp8", "fp8"])
def test_low_precision_all_gather_two_gpu_checkpoint_resume(tmp_path, monkeypatch, emulated, dtype):
    if torch.version.hip is not None or not IS_CUDA_AVAILABLE or runner_device_count() < _LAUNCH.nproc:
        pytest.skip("Requires two NVIDIA GPUs.")
    if any(get_gpu_compute_capability(rank) < 80 for rank in range(_LAUNCH.nproc)):
        pytest.skip("Requires CUDA GPUs with native BF16 support.")
    minimum = 100 if dtype == "mxfp8" else 89
    if not emulated and any(get_gpu_compute_capability(rank) < minimum for rank in range(_LAUNCH.nproc)):
        pytest.skip(f"Requires native {dtype} on SM{minimum}+.")
    pytest.importorskip("torchao")
    monkeypatch.setenv("MODELING_BACKEND", "veomni")
    torchrun(_worker, _LAUNCH.nproc, str(tmp_path), emulated, dtype)


_cpu_mesh = pytest.mark.launch_plan(provider=LaunchSpec(device="cpu"))


@pytest.fixture
def gloo_mesh(tmp_path):
    """Single-rank Gloo mesh: the wiring checks below never actually shard."""
    if not dist.is_gloo_available():
        pytest.skip("CPU FSDP test requires Gloo.")
    dist.init_process_group("gloo", init_method=(tmp_path / "rdzv").as_uri(), rank=0, world_size=1)
    try:
        yield init_device_mesh("cpu", (1,))
    finally:
        dist.destroy_process_group()


@_cpu_mesh
def test_installs_only_the_resolved_llama_projections(gloo_mesh):
    pytest.importorskip("torchao")
    from torch import nn
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    from veomni.distributed.fsdp2.low_precision_all_gather import (
        has_mxfp8_all_gather_targets,
        register_mxfp8_all_gather,
    )
    from veomni.models.transformers.llama.modeling_llama import LlamaDecoderLayer

    config = tiny_llama_config()
    ops = eager_ops_config()
    mxfp8 = {"name": "torchao", "kwargs": {"dtype": "mxfp8", "emulated": True}}
    ops.linear_implementation = {"name": "eager", "overrides": [{"site": r"layers\.0\.k_proj", **mxfp8}]}
    ops.gated_mlp_implementation = {"name": "eager", "overrides": [{"site": r"layers\.1\.mlp", **mxfp8}]}
    config._set_ops_implementation(ops)
    model = nn.Sequential(*(LlamaDecoderLayer(config, idx) for idx in range(2)))
    assert has_mxfp8_all_gather_targets(model)
    assert not has_mxfp8_all_gather_targets(model[0].mlp)
    fully_shard(model, mesh=gloo_mesh, mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16))

    assert register_mxfp8_all_gather(model) == 4
    assert {name for name, p in model.named_parameters() if hasattr(p._local_tensor, "fsdp_pre_all_gather")} == {
        "0.self_attn.k_proj.weight",
        "1.mlp.gate_proj.weight",
        "1.mlp.up_proj.weight",
        "1.mlp.down_proj.weight",
    }


@_cpu_mesh
@pytest.mark.parametrize("both_selected, error", [(False, "also used by"), (True, "same FSDP unit")])
def test_cross_block_shared_projection_weights(gloo_mesh, monkeypatch, both_selected, error):
    """The Gloo fixture only establishes the process group that the parallel state reuses."""
    pytest.importorskip("torchao")

    from veomni.distributed import torch_parallelize
    from veomni.distributed.parallel_state import _init_parallel_state, clear_parallel_state
    from veomni.models.transformers.llama.modeling_llama import LlamaForCausalLM

    config = tiny_llama_config()
    ops = eager_ops_config()
    ops.linear_implementation = {
        "name": "eager",
        "overrides": [
            {
                "site": r"layers\.\d+\.q_proj" if both_selected else r"layers\.0\.q_proj",
                "name": "torchao",
                "kwargs": {"dtype": "mxfp8", "emulated": True},
            }
        ],
    }
    config._set_ops_implementation(ops)
    with torch.device("meta"):
        model = LlamaForCausalLM(config)
    first, second = model.model.layers
    second.self_attn.q_proj.weight = first.self_attn.q_proj.weight
    monkeypatch.setattr(torch_parallelize, "get_device_type", lambda: "cpu")
    _init_parallel_state(device_type="cpu")
    try:
        with pytest.raises(ValueError, match=error):
            torch_parallelize.parallelize_model_fsdp2(model, init_device="meta", low_precision_all_gather=["mxfp8"])
    finally:
        clear_parallel_state()
