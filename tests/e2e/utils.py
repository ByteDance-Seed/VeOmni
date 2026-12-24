import os
import re
from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
import torch
from rich.console import Console
from rich.table import Table
from rich.text import Text

from scripts.ci.accelerator.launch_plan import CasePlan, LaunchSpec

from ..tools import DummyDataset as DummyDataset
from ..tools import ParallelConfig


def parse_training_log(log_content) -> pd.DataFrame:
    pattern = re.compile(
        r"Epoch\s+(?P<epoch>\d+)/(?P<total_epochs>\d+):"
        r".*?(?P<step>\d+)/(?P<total_steps>\d+)"
        r".*?total_loss:\s+(?P<loss>[\d\.]+)"
        r".*?grad_norm:\s+(?P<grad_norm>[\d\.]+)"
        r".*?lr:\s+(?P<lr>[\d\.eE+-]+)"
    )

    data = []

    for match in pattern.finditer(log_content):
        row = match.groupdict()
        parsed_row = {
            "epoch": int(row["epoch"]),
            "total_epochs": int(row["total_epochs"]),
            "step": int(row["step"]),
            "total_steps": int(row["total_steps"]),
            "loss": float(row["loss"]),
            "grad_norm": float(row["grad_norm"]),
            "lr": float(row["lr"]),
        }
        parsed_row["global_step"] = (parsed_row["epoch"] - 1) * parsed_row["total_steps"] + parsed_row["step"]
        data.append(parsed_row)

    return pd.DataFrame(data)


def check_metric(base_series, compare_series, name, rtol=1e-5, atol=1e-5):
    a = base_series.to_numpy()
    b = compare_series.to_numpy()

    if len(a) != len(b):
        raise AssertionError(f"[{name}] Length mismatch: base({len(a)}) vs compare({len(b)})")

    is_close = np.isclose(a, b, rtol=rtol, atol=atol)

    if not np.all(is_close):
        first_mismatch = np.where(~is_close)[0][0]
        max_diff = np.max(np.abs(a - b))

        err_msg = (
            f"\n❌ [{name}] Comparison failed!\n"
            f"Max Absolute Error: {max_diff:.2e}\n"
            f"First mismatch at index: {first_mismatch}\n"
            f"Base value: {a[first_mismatch]:.8f}\n"
            f"Compare value: {b[first_mismatch]:.8f}\n"
            f"Tolerances: rtol={rtol}, atol={atol}"
        )
        raise AssertionError(err_msg)


def compare_log(base_log_df: pd.DataFrame, compare_log_df: pd.DataFrame):
    check_metric(base_log_df["loss"], compare_log_df["loss"], name="loss")
    check_metric(base_log_df["grad_norm"], compare_log_df["grad_norm"], name="grad_norm")


@dataclass(frozen=True)
class ParallelMode:
    sp_size: int
    ep_size: int

    def __str__(self):
        return f"sp{self.sp_size}_ep{self.ep_size}"


_SP_SIZE = [1, 2]
_EP_SIZE = [1, 2]
_WAN_BFLOAT16_TRAINING_ARGS = [
    "--model.accelerator.fsdp_config.mixed_precision.enable=True",
    "--model.accelerator.fsdp_config.mixed_precision.param_dtype=bfloat16",
    "--model.accelerator.fsdp_config.mixed_precision.cast_forward_inputs=True",
]
_GPT_OSS_FA4_QUACK_TRAINING_ARGS = [
    "--model.ops_implementation.attn_implementation=flash_attention_4",
    "--model.ops_implementation.moe_implementation=fused_quack",
]


_FULL_8GPU_MOE_MODELS = {"qwen3_moe"}


def _base_model_modes():
    modes = []
    for sp_size in _SP_SIZE:
        modes.append(ParallelMode(sp_size, 1))
    return modes


def _moe_model_modes(*, full_matrix: bool = False, max_sp_size=None, max_ep_size=None):
    if full_matrix:
        return [ParallelMode(sp_size, ep_size) for sp_size in _SP_SIZE for ep_size in _EP_SIZE]
    if max_sp_size == 1:
        return [ParallelMode(1, 1), ParallelMode(1, 2)]
    if max_ep_size == 1:
        return [ParallelMode(1, 1), ParallelMode(2, 1)]
    return [ParallelMode(1, 1), ParallelMode(2, 2)]


def parallel_launches(
    is_moe,
    max_sp_size=None,
    max_ep_size=None,
    *,
    model_name: str | None = None,
    min_sp_size: int | None = None,
):
    full_8gpu = bool(is_moe and model_name in _FULL_8GPU_MOE_MODELS)
    if is_moe and model_name == "gpt_oss":
        # Keep a baseline and change SP, then EP, for the dedicated Quack variant.
        modes = [ParallelMode(1, 1), ParallelMode(2, 1), ParallelMode(2, 2)]
    elif is_moe:
        modes = _moe_model_modes(full_matrix=full_8gpu, max_sp_size=max_sp_size, max_ep_size=max_ep_size)
    else:
        modes = _base_model_modes()
    return [
        (mode, LaunchSpec(nproc=(mode.sp_size * 4) if full_8gpu else 4))
        for mode in modes
        if (min_sp_size is None or mode.sp_size >= min_sp_size)
        and (max_sp_size is None or mode.sp_size <= max_sp_size)
        and (max_ep_size is None or mode.ep_size <= max_ep_size)
    ]


def alignment_plan(
    capabilities,
    is_moe=False,
    max_sp_size=None,
    max_ep_size=None,
    *,
    model_name: str | None = None,
    min_sp_size: int | None = None,
):
    launches = [
        launch
        for _, launch in parallel_launches(
            is_moe,
            max_sp_size,
            max_ep_size,
            model_name=model_name,
            min_sp_size=min_sp_size,
        )
    ]
    return CasePlan.sequential(*launches)


def alignment_case_plan(context):
    return alignment_plan(
        context.capabilities,
        **{
            key: context.params[key]
            for key in ("is_moe", "max_sp_size", "max_ep_size", "model_name")
            if key in context.params
        },
    )


def prepare_exec_cmd(
    test_tasks: list[str],
    model_name: str,
    config_path: str,
    model_path: str,
    train_path: str,
    output_dir: str,
    is_moe: bool,
    max_sp_size: int | None = None,
    max_ep_size: int | None = None,
    min_sp_size: int | None = None,
) -> list[tuple[str, dict]]:
    launches = parallel_launches(
        is_moe,
        max_sp_size,
        max_ep_size,
        model_name=model_name,
        min_sp_size=min_sp_size,
    )

    command_list = []
    for task in test_tasks:
        for mode, launch in launches:
            task_name = f"{model_name}_{task}_{mode}"
            cmd_kwargs = dict(
                script=f"tests/train_scripts/{task}.py",
                config_path=config_path,
                model_path=model_path,
                train_path=train_path,
                output_dir=os.path.join(output_dir, task_name),
                parallel_config=ParallelConfig(sp_size=mode.sp_size, ep_size=mode.ep_size, fsdp_mode="fsdp2"),
                nproc=launch.nproc,
                # Forwarded to ``resolve_ops_overrides`` inside
                # ``build_torchrun_cmd`` so per-model NPU eager fallbacks
                # (e.g. DeepSeek-V3 RMSNorm/RoPE, Qwen2-VL multimodal RoPE)
                # are emitted on the NPU side.
                model_name=model_name,
            )
            if model_name == "wan_t2v":
                cmd_kwargs["extra_args"] = list(_WAN_BFLOAT16_TRAINING_ARGS)
            elif model_name in ("deepseek_v4", "minimax_m3_vl"):
                # fused_triton MoE needs bf16/fp16 activations; the toy
                # checkpoint is materialized in float32.
                cmd_kwargs["extra_args"] = list(_WAN_BFLOAT16_TRAINING_ARGS)
            elif model_name == "gpt_oss":
                cmd_kwargs["extra_args"] = list(_GPT_OSS_FA4_QUACK_TRAINING_ARGS)
            elif model_name == "glm5_next":
                # KDA/DSA reject packed multi-sample rows at runtime.
                cmd_kwargs["extra_args"] = ["--train.dyn_bsz=False"]
            command_list.append((task_name, cmd_kwargs))

    return command_list


def print_all_values(output_dict, value_key: str, model_type: str = ""):
    console = Console(width=200)
    table = Table(title=f"Alignment Result: [bold magenta]{model_type} {value_key}[/bold magenta]")

    table.add_column("Task", style="cyan", justify="left", no_wrap=True)

    table.add_column(value_key.upper(), style="bold green", justify="right")

    for task_name, output in output_dict.items():
        row_cells = []
        row_cells.append(Text(task_name))

        val_list = output.get(value_key)
        row_cells.append(", ".join([f"{v:.8f}" for v in val_list]))

        table.add_row(*row_cells)

    console.print(table)


def compare_multi_items(model_name: str, outputs_dict: Dict, rtol=0.01, atol=0.01):
    base_task = next(iter(outputs_dict))
    base_output = outputs_dict[base_task]

    base_keys = set(base_output.keys())
    for task, output in outputs_dict.items():
        if task == base_task:
            continue
        if set(output.keys()) != base_keys:
            raise AssertionError(
                f"Output keys for task '{task}' do not match base task '{base_task}': "
                f"missing={base_keys - output.keys()}, extra={output.keys() - base_keys}"
            )
        for key in base_keys:
            try:
                torch.testing.assert_close(
                    output[key],
                    base_output[key],
                    rtol=rtol,
                    atol=atol,
                )
            except AssertionError as e:
                print_all_values(outputs_dict, key, model_name)
                raise AssertionError(f"{key} not match") from e
