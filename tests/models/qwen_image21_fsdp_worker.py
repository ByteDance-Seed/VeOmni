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

"""Distributed Qwen-Image 2.1 gradient and optimizer-update parity worker."""

from __future__ import annotations

import os
import sys
from math import prod
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor

from tests.models.diffusers.test_qwen_image21 import sample_inputs, tiny_config, tiny_ops
from veomni.arguments import parse_args
from veomni.arguments.arguments_types import AcceleratorConfig, MixedPrecisionConfig
from veomni.distributed.parallel_state import (
    clear_parallel_state,
    get_parallel_state,
    init_parallel_state_from_config,
    use_parallel_state,
)
from veomni.distributed.torch_parallelize import build_parallelize_model
from veomni.models import build_foundation_model
from veomni.models.diffusers.qwen_image21.qwen_image21_condition import modeling_qwen_image21_condition as condition
from veomni.models.diffusers.qwen_image21.qwen_image21_condition.configuration_qwen_image21_condition import (
    QwenImage21ConditionModelConfig,
)
from veomni.models.diffusers.qwen_image21.qwen_image21_transformer.modeling_qwen_image21_transformer import (
    QwenImage21Transformer2DModel,
)
from veomni.trainer.base import BaseTrainer
from veomni.trainer.callbacks import TrainerState
from veomni.trainer.dit_trainer import DiTTrainer, OfflineEmbeddingSaver, VeOmniDiTArguments
from veomni.utils.device import IS_CUDA_AVAILABLE, IS_NPU_AVAILABLE, get_device_type, get_dist_comm_backend, set_device


def tree_to(value, device):
    if torch.is_tensor(value):
        return value.detach().clone().to(device)
    if isinstance(value, dict):
        return {key: tree_to(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [tree_to(item, device) for item in value]
    return value


def full_cpu(value):
    if isinstance(value, DTensor):
        value = value.full_tensor()
    return value.detach().cpu()


def reference_forward(model, samples, targets):
    predictions = [
        model(**sample, return_dict=False)[0][:, -prod(sample["img_shapes"][0][-1]) :] for sample in samples
    ]
    loss = torch.stack([F.mse_loss(prediction, target) for prediction, target in zip(predictions, targets)]).mean()
    return predictions, loss


def candidate_forward(model, samples, targets, weights=None):
    result = model(
        **{key: [sample[key] for sample in samples] for key in samples[0]},
        training_target=targets,
        loss_weight=weights,
    )
    return result.predictions, result.loss["mse_loss"]


def parallel_config(world_size, ulysses):
    return AcceleratorConfig(
        dp_replicate_size=1,
        dp_shard_size=world_size // ulysses,
        ulysses_size=ulysses,
    )


def check_shared_fingerprint(root):
    config = QwenImage21ConditionModelConfig(base_model_path=str(root), force_rehash=True)
    vae = {"latents_mean": [0.0], "latents_std": [1.0]}
    rank = torch.distributed.get_rank()
    with patch.object(condition, "snapshot_manifest", return_value={"vae/config.json": [1, 2, str(rank)]}) as scan:
        fingerprint = condition.condition_fingerprint(config, vae, None, metadata_only=True)
        assert scan.call_count == int(rank == 0)
        fingerprints = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(fingerprints, fingerprint)
        assert len(set(fingerprints)) == 1
    with pytest.raises(RuntimeError, match="Missing Qwen-Image 2.1 condition files"):
        condition.condition_fingerprint(config, vae, None, metadata_only=False)


def check_offline_sp_epoch(cache):
    if torch.distributed.get_rank() == 0:
        saver = OfflineEmbeddingSaver(str(cache), dataset_length=4)
        for index in range(4):
            saver.save({"sample_id": index})
    torch.distributed.barrier()

    argv = [
        "train_dit.py",
        "configs/dit/qwen_image21_offline.yaml",
        "--data.train_path",
        str(cache),
        "--model.accelerator.ulysses_size",
        "2",
        "--train.global_batch_size",
        "2",
    ]
    with patch.object(sys, "argv", argv):
        args = parse_args(VeOmniDiTArguments)

    trainer = DiTTrainer.__new__(DiTTrainer)
    trainer.training_task = args.train.training_task
    base = trainer.base = BaseTrainer.__new__(BaseTrainer)
    base.args = args
    base.state = TrainerState()
    base._callbacks = []
    base.model = Mock(args=args.model, parallel_state=get_parallel_state())
    trainer._build_data_transform()
    trainer._build_dataset()
    trainer._build_dataloader()

    # Fail before an extra broadcast would strand the non-reading SP ranks.
    assert args.train_steps == 2
    trainer.forward_backward_step = Mock(return_value=(torch.zeros(()), {}))
    with patch.object(base, "destroy_distributed"):
        trainer.train()
    assert base.state.global_step == base.model.optimizer.step.call_count == 2
    if base.data_iterator is not None:
        assert next(base.data_iterator, None) is None


def parity_inputs(cpu_sp, step):
    if cpu_sp is not None:
        # Only ranks processing the same DP sample share these inputs.
        torch.manual_seed(80 + step * torch.distributed.get_world_size() + cpu_sp.dp_rank)
    text, edit = [sample_inputs(edit, requires_grad=False) for edit in (False, True)]
    if cpu_sp is not None:
        # Five joint tokens exercise padding across two Ulysses ranks.
        text["hidden_states"] = text["hidden_states"][:, :4]
        text["img_shapes"] = [[(1, 2, 2)]]
        text["encoder_hidden_states"] = text["encoder_hidden_states"][:, :1]
        text["encoder_hidden_states_mask"] = text["encoder_hidden_states_mask"][:, :1]
        text["img_mask"] = text["img_mask"][:, 2:-1]
    samples = [text, edit]
    targets = [torch.randn(1, prod(sample["img_shapes"][0][-1]), 8) for sample in samples]
    return samples, targets


def check_two_updates(plain, parallel, state_name, *, cpu_sp=None, cpu_reference=None, bf16_sp=False):
    """Compare predictions, gradients and two SGD updates with the unsharded model."""

    atol, grad_atol = (3e-6, 5e-6) if cpu_sp is not None else (2e-5, 2e-5)

    def compare(actual, expected, name, tol):
        if not bf16_sp:
            torch.testing.assert_close(actual, expected, atol=tol, rtol=10 * tol, msg=name)
            return
        # Sequence slicing changes the accumulation order before FP32 reduction.
        actual, expected = actual.float(), expected.float()
        difference = actual - expected
        assert difference.norm() <= 0.02 * expected.norm() + 1e-7, name
        assert difference.abs().max() <= 0.02 * expected.abs().max() + 2e-5, name

    models = (plain, parallel) if cpu_reference is None else (plain, parallel, cpu_reference)
    optimizers = [torch.optim.SGD(model.parameters(), lr=0.01, foreach=False) for model in models]
    params, sharded = dict(plain.named_parameters()), dict(parallel.named_parameters())
    cpu = dict(cpu_reference.named_parameters()) if cpu_reference is not None else None
    assert params.keys() == sharded.keys() and (cpu is None or cpu.keys() == params.keys())
    for key, param in params.items():
        torch.testing.assert_close(full_cpu(sharded[key]), full_cpu(param), atol=0, rtol=0)
    lengths = []
    weights = None
    if cpu_sp is not None:
        weights = [torch.tensor(0.7), torch.tensor(1.3)]
        parallel.transformer_blocks[0].register_forward_pre_hook(lambda _, args: lengths.append(args[0].shape[1]))
    else:
        cpu_samples, cpu_targets = parity_inputs(None, 0)
        samples, targets = tree_to(cpu_samples, get_device_type()), tree_to(cpu_targets, get_device_type())
    for step in range(2):
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        if cpu_sp is not None:
            samples, targets = parity_inputs(cpu_sp, step)
        predictions, loss = candidate_forward(plain, samples, targets, weights)
        if cpu_reference is not None:
            ref_predictions, ref_loss = reference_forward(cpu_reference, cpu_samples, cpu_targets)
            torch.testing.assert_close(loss.cpu(), ref_loss, atol=3e-5, rtol=3e-4)
            torch.testing.assert_close([p.cpu() for p in predictions], ref_predictions, atol=3e-5, rtol=3e-4)
            ref_loss.backward()
        loss.backward()
        with use_parallel_state(state_name):
            lengths.clear()
            actual, actual_loss = candidate_forward(parallel, samples, targets, weights)
            if cpu_sp is not None:
                assert lengths == [
                    (s["hidden_states"].shape[1] + int((~s["img_mask"]).sum()) + cpu_sp.sp_size - 1) // cpu_sp.sp_size
                    for s in samples
                ]
            compare(actual_loss, loss, "loss", atol)
            for result, expected in zip(actual, predictions, strict=True):
                compare(result, expected, "prediction", atol)
            actual_loss.backward()

        before = {}
        nonzero = False
        for key, param in params.items():
            before[key] = full_cpu(param).clone()
            grad, actual_grad = param.grad, sharded[key].grad
            if grad is None and cpu_sp is None:
                assert actual_grad is None and (cpu is None or cpu[key].grad is None), key
                continue
            for value in (grad, actual_grad):
                assert value is not None, key
                if cpu_sp is not None:
                    # Match FSDP2's average across the DP and SP ranks.
                    torch.distributed.all_reduce(value, group=cpu_sp.fsdp_group)
                    value.div_(torch.distributed.get_world_size())
            grad, actual_grad = full_cpu(grad), full_cpu(actual_grad)
            assert torch.isfinite(grad).all() and torch.isfinite(actual_grad).all(), key
            nonzero |= bool(torch.count_nonzero(grad))
            if cpu is not None:
                torch.testing.assert_close(grad, cpu[key].grad, atol=5e-5, rtol=5e-4, msg=key)
            compare(actual_grad, grad, key, grad_atol)
        assert nonzero
        for optimizer in optimizers:
            optimizer.step()
        changed = False
        for key, param in params.items():
            updated = full_cpu(param)
            changed |= not torch.equal(updated, before[key])
            torch.testing.assert_close(
                full_cpu(sharded[key]), updated, atol=atol, rtol=10 * atol, msg=f"step {step}: {key}"
            )
        assert changed


def run_cpu_sp(output_dir):
    torch.set_num_threads(1)
    torch.utils.checkpoint.DefaultDeviceType.set_device_type("cpu")
    torch.distributed.init_process_group("gloo")
    world = torch.distributed.get_world_size()
    assert world == 4
    try:
        check_shared_fingerprint(Path(output_dir) / "conditions")
        init_parallel_state_from_config(AcceleratorConfig(cp_size=2), name="cp")
        with use_parallel_state("cp"), pytest.raises(NotImplementedError, match="cp_size=1"):
            QwenImage21Transformer2DModel(tiny_config())
        init_parallel_state_from_config(parallel_config(world, 1), name="reference")
        for gradient_checkpointing in (False, True):
            name = f"sp-gc{int(gradient_checkpointing)}"
            init_parallel_state_from_config(parallel_config(world, 2), name=name)
            torch.manual_seed(427)
            with use_parallel_state("reference"):
                reference = QwenImage21Transformer2DModel(tiny_config()).train()
            with use_parallel_state(name):
                state = get_parallel_state()
                if not gradient_checkpointing:
                    check_offline_sp_epoch(Path(output_dir) / "offline")
                candidate = QwenImage21Transformer2DModel(tiny_config()).train()
            candidate.load_state_dict(reference.state_dict(), strict=True)
            if gradient_checkpointing:
                candidate.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            with use_parallel_state("reference"):
                check_two_updates(reference, candidate, name, cpu_sp=state)
    finally:
        torch.distributed.destroy_process_group()
        clear_parallel_state()


def run_accelerator_case(checkpoint, *, bf16, sequence_parallel):
    device = get_device_type()
    world_size = torch.distributed.get_world_size()
    with use_parallel_state("base"):
        torch.manual_seed(427)
        config = tiny_config()
        reference = QwenImage21Transformer2DModel(config).eval()
        unsharded = QwenImage21Transformer2DModel(tiny_config()).train()
        unsharded.load_state_dict(reference.state_dict(), strict=True)
        if torch.distributed.get_rank() == 0:
            unsharded.save_pretrained(checkpoint)
        torch.distributed.barrier()
        unsharded.to(device)
        if bf16:
            unsharded.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            # A singleton mesh matches FSDP's FP32 master weights and BF16
            # computation on one device, without cross-rank parameter sharding.
            singleton_mesh = DeviceMesh(
                device, torch.arange(world_size).reshape(world_size, 1), mesh_dim_names=("replica", "single")
            )["single"]
            policy = MixedPrecisionPolicy(
                param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False
            )
            for block in unsharded.transformer_blocks:
                fully_shard(block, mesh=singleton_mesh, mp_policy=policy)
            fully_shard(unsharded, mesh=singleton_mesh, mp_policy=policy)
        with use_parallel_state("sequence" if sequence_parallel else "base"):
            sharded = build_foundation_model(
                str(checkpoint),
                init_device="meta",
                torch_dtype="float32",
                ops_implementation=tiny_ops(),
            )
            sharded = build_parallelize_model(
                sharded,
                weights_path=str(checkpoint),
                init_device="meta",
                mixed_precision=MixedPrecisionConfig(enable=bf16, cast_forward_inputs=False),
                enable_gradient_checkpointing=bf16,
                enable_reshard_after_forward=True,
            ).train()
        if bf16:
            assert unsharded.gradient_checkpointing and sharded.gradient_checkpointing
        assert any(isinstance(parameter, DTensor) for parameter in sharded.parameters())
        check_two_updates(
            unsharded,
            sharded,
            "sequence" if sequence_parallel else "base",
            cpu_reference=None if bf16 else reference,
            bf16_sp=bf16 and sequence_parallel,
        )


def main(output_dir, mode):
    if mode == "sp-cpu":
        with patch("veomni.distributed.parallel_state.get_device_type", return_value="cpu"):
            run_cpu_sp(output_dir)
        return
    if mode != "accelerator" or not (IS_CUDA_AVAILABLE or IS_NPU_AVAILABLE):
        raise RuntimeError("The accelerator suite requires two GPUs or NPUs.")
    set_device(int(os.environ["LOCAL_RANK"]))
    torch.set_num_threads(1)
    torch.distributed.init_process_group(get_dist_comm_backend())
    try:
        world_size = torch.distributed.get_world_size()
        assert world_size == 2
        init_parallel_state_from_config(parallel_config(world_size, 1), name="base")
        init_parallel_state_from_config(parallel_config(world_size, 2), name="sequence")
        for sequence_parallel in (False, True):
            for bf16 in (False, True):
                case = f"sp{int(sequence_parallel)}-bf16{int(bf16)}"
                run_accelerator_case(Path(output_dir) / case, bf16=bf16, sequence_parallel=sequence_parallel)
    finally:
        torch.distributed.destroy_process_group()
        clear_parallel_state()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
