"""Four-device precision and physical telemetry checks with a synthetic hotspot."""

import gc
import importlib.util
import json
import math
import os
import textwrap
from pathlib import Path

import pytest
import torch

from scripts.ci.accelerator.launch_plan import CasePlan, LaunchSpec
from tests.tools.launch_utils import run_bounded_process_group
from veomni.utils.device import IS_CUDA_AVAILABLE, IS_NPU_AVAILABLE, get_torch_device


_REQUIRED_DEVICES = 4
_EP_BALANCE_LAUNCH = LaunchSpec(nproc=_REQUIRED_DEVICES)
_CONFIG_PATH = Path("tests/toy_config/qwen3_5_moe_toy/config.json")
_STRICT_E2E_ENV = "VEOMNI_REQUIRE_EP_BALANCE_E2E"
_RTOL = 1e-3
_ATOL = 1e-4
_TELEMETRY_KEYS = {
    "before": "moe/ep_rank_imbalance_before/avg",
    "after": "moe/ep_rank_imbalance_after/avg",
    "replicas": "moe/ep_active_replicas/sum",
    "moved_tokens": "moe/ep_moved_tokens/sum",
    "moved_fraction": "moe/ep_moved_token_fraction/avg",
    "total_tokens": "moe/ep_total_routed_tokens/sum",
}

_WRAPPER_SOURCE = r"""
import json
import numbers
import os
import sys
from collections import defaultdict

cache_root = os.environ.get("VEOMNI_EP_BALANCE_TRITON_CACHE")
if cache_root is not None:
    os.environ["TRITON_CACHE_DIR"] = os.path.join(cache_root, os.environ["LOCAL_RANK"])

import torch

sys.path.insert(0, os.environ["VEOMNI_REPO_ROOT"])

from tests.train_scripts.train_vlm_test import TestVLMTrainer
from veomni.arguments import parse_args
from veomni.models.transformers.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeExperts
from veomni.trainer.callbacks import Callback
from veomni.trainer.vlm_trainer import VeOmniVLMArguments
from veomni.utils.moe_router_replay import get_active_replay, set_active_replay


class HotspotReplay:
    def __init__(self, ep_size):
        self.experts = [0, 1] if ep_size == 2 else [0, 4]

    def on_router_forward(self, module, routing_scores, top_indices):
        assert module.__class__.__name__ == "Qwen3_5MoeTopKRouter"
        assert top_indices.ndim == 2 and top_indices.shape[-1] == 2
        return top_indices.new_tensor(self.experts).expand_as(top_indices).clone()


def learning_rates(optimizer):
    children = getattr(optimizer, "optimizers_dict", None)
    if children is not None:
        for child in children.values():
            yield from learning_rates(child)
    else:
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                yield id(parameter), float(group["lr"])


class EnvelopeLogSink(Callback):
    def __init__(self, trainer):
        super().__init__(trainer)
        self.metrics = defaultdict(list)
        self.experts = {n: p for n, p in trainer.model.named_parameters() if ".experts." in n and p.requires_grad}
        assert self.experts
        self.previous = self.snapshot()
        self.precision = {"initial": self.previous, "gradients": [], "parameters": [],
                          "lr_scaled_updates": [], "learning_rates": []}
        clip = trainer.model.clip_grad_norm

        def capture(*args, **kwargs):
            norm = clip(*args, **kwargs)
            self.precision["gradients"].append(self.snapshot(gradients=True))
            rates = {}
            for key, rate in learning_rates(trainer.model.optimizer):
                previous = rates.setdefault(key, rate)
                assert previous == rate
            self.precision["learning_rates"].append({n: rates[id(p)] for n, p in self.experts.items()})
            return norm

        trainer.model.clip_grad_norm = capture

    def snapshot(self, gradients=False):
        def local(value):
            shard = value.to_local() if hasattr(value, "to_local") else value
            return shard.detach().cpu().clone()
        return {n: local(p.grad if gradients else p) for n, p in self.experts.items()}

    def on_step_end(self, state, loss, loss_dict, grad_norm, **kwargs):
        current = self.snapshot()
        rates = self.precision["learning_rates"][-1]
        self.precision["parameters"].append(current)
        self.precision["lr_scaled_updates"].append({
            n: (value.float() - self.previous[n].float()) / (rates[n] or 1.0) for n, value in current.items()
        })
        self.previous = current
        for name, value in dict(self.trainer.step_env_metrics, loss=loss, grad_norm=grad_norm).items():
            if name in ("loss", "grad_norm", "moe/max_vio/avg") or (name.startswith("moe/ep_") and isinstance(value, numbers.Real)):
                self.metrics[name].append(float(value))

    def on_train_end(self, state, **kwargs):
        train = self.trainer.args.train
        output = train.checkpoint.output_dir
        os.makedirs(output, exist_ok=True)
        torch.save(self.precision, os.path.join(output, f"expert_precision_rank{train.global_rank}.pt"))
        if train.global_rank == 0:
            with open(os.path.join(output, "moe_ep_balance_metrics.json"), "w") as handle:
                json.dump(self.metrics, handle, allow_nan=False)


if __name__ == "__main__":
    assert os.environ["CUDA_LAUNCH_BLOCKING"] == "0", "EP tests require asynchronous CUDA launches"
    args = parse_args(VeOmniVLMArguments)
    trainer = TestVLMTrainer(args)
    balance = args.train.moe_ep_load_balance
    mode = os.environ["VEOMNI_EP_BALANCE_RUN_LABEL"]
    assert balance.enabled is (mode != "baseline") and balance.optimize_memory is (mode == "memory")
    assert args.model.accelerator.gradient_checkpointing.enable is (os.environ["EP_TEST_AC"] == "True")
    experts = [m for m in trainer.base.model.model.modules() if isinstance(m, Qwen3_5MoeExperts)]
    assert experts and all((m._veomni_ep_load_balancer is not None) == balance.enabled for m in experts)
    trainer.base.logdictsave_callback = EnvelopeLogSink(trainer.base)
    previous_replay = get_active_replay()
    try:
        set_active_replay(HotspotReplay(args.model.accelerator.ep_size))
        trainer.train()
    finally:
        set_active_replay(previous_replay)

"""


def _prerequisite_unavailable(reason: str) -> None:
    if os.environ.get(_STRICT_E2E_ENV) == "1":
        pytest.fail(reason, pytrace=False)
    pytest.skip(reason)


def _require_accelerators():
    if not (IS_CUDA_AVAILABLE or IS_NPU_AVAILABLE) or get_torch_device().device_count() < _REQUIRED_DEVICES:
        _prerequisite_unavailable("Requires four NVIDIA CUDA or Ascend NPU devices")
    packages = ("torch_npu", "triton")
    if IS_CUDA_AVAILABLE:
        if torch.version.hip is not None or any(
            get_torch_device().get_device_capability(i) < (8, 0) for i in range(_REQUIRED_DEVICES)
        ):
            _prerequisite_unavailable("Requires NVIDIA CUDA with compute capability >= 8.0")
        packages = ("triton", "fla", "flash_attn", "liger_kernel")
    for name in packages:
        if importlib.util.find_spec(name) is None:
            _prerequisite_unavailable(f"Missing required package {name}")
    if IS_NPU_AVAILABLE:
        from veomni.ops.kernels.moe_experts.standard.npu import _is_triton_ascend_available

        if not _is_triton_ascend_available():
            _prerequisite_unavailable("Ascend EP training requires the Triton-Ascend backend")


def _materialize_checkpoint(config_path: Path, output_path: Path) -> None:
    from tests.tools.training_utils import make_eager_ops_config
    from veomni.models.auto import build_foundation_model
    from veomni.utils.device import empty_cache

    torch.manual_seed(0)
    model = build_foundation_model(
        config_path=str(config_path),
        weights_path=None,
        torch_dtype="float32",
        init_device="cpu",
        ops_implementation=make_eager_ops_config(),
    )
    model.save_pretrained(output_path, save_original_format=False)
    del model
    gc.collect()
    empty_cache()


def _backend_args():
    backend = "npu" if IS_NPU_AVAILABLE else "fla"
    args = [f"--train.dyn_bsz={not IS_NPU_AVAILABLE}"]
    if IS_CUDA_AVAILABLE:
        args.append("--model.ops_implementation.moe_implementation=fused_triton")
    return args + [
        f"--model.ops_implementation.{op}_implementation={backend}"
        for op in ("rms_norm_gated", "causal_conv1d", "chunk_gated_delta_rule")
    ]


def _balance_launch_plan(context):
    return CasePlan.sequential(*([_EP_BALANCE_LAUNCH] * (1 + len(context.params["modes"]))))


@pytest.mark.launch_plan(provider=_balance_launch_plan)
@pytest.mark.parametrize(
    "ep_size,checkpointing,modes",
    [
        pytest.param(2, False, ("legacy", "memory"), id="ep2"),
        pytest.param(4, False, ("legacy", "memory"), id="ep4"),
        pytest.param(2, True, ("memory",), id="ep2-ac"),
        pytest.param(4, True, ("memory",), id="ep4-ac"),
    ],
)
def test_qwen3_5_moe_ep_load_balance_matched_precision_and_telemetry(tmp_path, ep_size, checkpointing, modes):
    _require_accelerators()

    from tests.tools import DummyDataset, ParallelConfig, build_torchrun_cmd

    toy_config = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
    assert toy_config["text_config"]["num_experts"] == 16
    assert toy_config["text_config"]["num_experts_per_tok"] == 2

    wrapper = tmp_path / "train_qwen3_5_moe_ep_balance.py"
    wrapper.write_text(textwrap.dedent(_WRAPPER_SOURCE), encoding="utf-8")
    config_path = tmp_path / "qwen3_5_moe_ep_balance_config.json"
    config_path.write_bytes(_CONFIG_PATH.read_bytes())
    checkpoint_dir = tmp_path / "checkpoint"
    _materialize_checkpoint(config_path, checkpoint_dir)
    dataset = DummyDataset(
        num_samples=24,
        seq_len=2048,
        dataset_type="qwen3vl",
        cache_name=f"qwen3_5_moe_ep_balance_{os.getpid()}",
    )

    baseline_output = tmp_path / "baseline"
    common_args = [
        "--train.seed=0",
        "--data.max_seq_len=2048",
        "--train.profile.enable=False",
        "--train.wandb.enable=False",
        f"--model.accelerator.gradient_checkpointing.enable={checkpointing}",
        "--train.moe_load_balance_monitor_interval=1",
        "--train.moe_ep_load_balance.max_replicas_per_rank=1",
        "--model.accelerator.fsdp_config.mixed_precision.enable=True",
        "--model.accelerator.fsdp_config.mixed_precision.param_dtype=bfloat16",
        "--model.accelerator.fsdp_config.mixed_precision.reduce_dtype=float32",
        "--model.accelerator.fsdp_config.mixed_precision.cast_forward_inputs=True",
        *_backend_args(),
    ]
    parallel = ParallelConfig(sp_size=1, ep_size=ep_size, fsdp_mode="fsdp2")
    env = dict(os.environ, CUDA_LAUNCH_BLOCKING="0", VEOMNI_REPO_ROOT=str(Path.cwd()), EP_TEST_AC=str(checkpointing))
    if IS_CUDA_AVAILABLE:
        env["VEOMNI_EP_BALANCE_TRITON_CACHE"] = str(tmp_path / "triton")
    try:
        for mode in ("baseline", *modes):
            flags = [
                f"--train.moe_ep_load_balance.enabled={mode != 'baseline'}",
                f"--train.moe_ep_load_balance.optimize_memory={mode == 'memory'}",
            ]
            command = build_torchrun_cmd(
                script=str(wrapper),
                config_path=str(config_path),
                model_path=str(checkpoint_dir),
                train_path=dataset.save_path,
                output_dir=str(tmp_path / mode),
                parallel_config=parallel,
                extra_args=common_args + flags,
                nproc=_REQUIRED_DEVICES,
                init_device="meta",
                model_name="qwen3_5_moe",
            )
            command[command.index("--train.max_steps=2")] = "--train.max_steps=3"
            run_bounded_process_group(command, env=dict(env, VEOMNI_EP_BALANCE_RUN_LABEL=mode), timeout=600.0)
            if mode != "baseline":
                _check_pair(baseline_output, tmp_path / mode, toy_config, checkpointing)
    finally:
        del dataset

    # Preserve all tensor dumps on failure, including the shared reference.
    for mode in ("baseline", *modes):
        for rank in range(_REQUIRED_DEVICES):
            (tmp_path / mode / f"expert_precision_rank{rank}.pt").unlink()


def _check_pair(baseline_output, candidate_output, toy_config, checkpointing):
    def curves(path):
        metrics = json.loads((path / "moe_ep_balance_metrics.json").read_text())
        for name, curve in metrics.items():
            assert len(curve) == 3 and all(map(math.isfinite, curve)), name
        return metrics

    baseline, candidate = curves(baseline_output), curves(candidate_output)
    for name in ("loss", "grad_norm"):
        torch.testing.assert_close(candidate[name], baseline[name], rtol=_RTOL, atol=_ATOL)
    assert "moe/max_vio/avg" in baseline and not any(k.startswith("moe/ep_") for k in baseline)
    for rank in range(_REQUIRED_DEVICES):
        filename = f"expert_precision_rank{rank}.pt"
        reference = torch.load(baseline_output / filename, weights_only=True)
        actual = torch.load(candidate_output / filename, weights_only=True)
        assert actual["learning_rates"] == reference["learning_rates"] and len(actual["learning_rates"]) == 3
        torch.testing.assert_close(actual["initial"], reference["initial"], rtol=0, atol=0)
        for phase in ("gradients", "parameters", "lr_scaled_updates"):
            assert len(actual[phase]) == len(reference[phase]) == 3
            torch.testing.assert_close(actual[phase], reference[phase], rtol=_RTOL, atol=_ATOL)

    metrics = {name: candidate[key] for name, key in _TELEMETRY_KEYS.items()}
    loads = list(zip(metrics["before"], metrics["after"], strict=True))
    assert all(a <= b for b, a in loads) and any(a < b for b, a in loads)
    # Two accumulated microbatches, four layers. Checkpointing replays each plan once.
    calls = 2 if checkpointing else 1
    total = toy_config["text_config"]["num_hidden_layers"] * 8 * 2048 * 2 * calls
    assert metrics["total_tokens"] == [total] * 3
    assert metrics["moved_tokens"] == [total // 2] * 3
    assert metrics["moved_fraction"] == [0.5] * 3
    assert metrics["replicas"] == [16 * calls] * 3
