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

"""Opt-in FSDPTurbo features for VeOmni's composed trainers."""

from contextlib import ExitStack, nullcontext
from copy import copy
from functools import partial
from typing import TYPE_CHECKING

from torch import nn

from ..arguments import ModelArguments, TrainingArguments, VeOmniArguments
from ..distributed.parallel_state import get_parallel_state
from ..models.model_runtime import VeOmniModelRuntime
from ..ops.registry import OpsSelection
from ..utils.device import get_torch_device
from .base import BaseTrainer


if TYPE_CHECKING:
    from fsdp_turbo.fsdp_turbo_config import FSDPTurboConfig
    from fsdp_turbo.memory.swap.swap_manager import SwapManager
    from torch import device as Device


_QUANT_FIELDS = {
    "quant_recipe",
    "quant_format",
    "block_size",
    "converters",
    "quant_apply_modules",
    "quant_ignored_modules",
    "extra_args",
}


def _parse_quantization(raw, model):
    from fsdp_turbo.fsdp_turbo_config import QuantizeConfig

    if "quantization" in raw:
        section = raw["quantization"]
        if not isinstance(section, dict) or set(section) != {"quantization_plan"} or "quantization_plan" in raw:
            raise ValueError("Specify quantization_plan only once, directly or under quantization.")
        plan = section["quantization_plan"]
    else:
        plan = raw.get("quantization_plan")
    if plan is None:
        return None
    if not isinstance(plan, dict) or set(plan) - _QUANT_FIELDS:
        raise ValueError(f"Unsupported quantization_plan. Supported fields: {sorted(_QUANT_FIELDS)}.")
    if plan.get("quant_recipe") is None:
        return None

    accelerator = model.accelerator
    fsdp = accelerator.fsdp_config
    if accelerator.init_device != "meta" or fsdp.fsdp_mode != "fsdp2":
        raise ValueError("Turbo quantization requires init_device=meta and fsdp_mode=fsdp2.")
    if (
        model.lora_config
        or fsdp.extra_parallel_only
        or fsdp.low_precision_reduce_scatter_comm
        or fsdp.low_precision_all_gather
    ):
        raise ValueError(
            "Turbo quantization conflicts with LoRA, extra_parallel_only or native low-precision communication."
        )
    converters = plan.get("converters")
    if not isinstance(converters, list) or not converters or not all(isinstance(c, str) for c in converters):
        raise ValueError("An active quantization_plan requires a non-empty converters list.")
    ops = model.ops_implementation
    if any(c.startswith("quantize.linear.") for c in converters):
        for key in ("linear_implementation", "gated_mlp_implementation"):
            if set(OpsSelection.from_config_value(getattr(ops, key)).all_impls()) - {None, "eager"}:
                raise ValueError(f"Turbo Linear requires {key}=eager or unset.")
    if any(c.startswith("quantize.moe.") for c in converters):
        impls = OpsSelection.from_config_value(ops.moe_implementation).all_impls()
        if set(impls) & {"qat", "deepgemm", "torchao", "torchao_ascend", "turbo"}:
            raise ValueError("Turbo MoE cannot be combined with a quantizing moe_implementation.")
    return QuantizeConfig(**plan, enable_fsdp_low_precision_all_gather=False)


def _patterns(value):
    return isinstance(value, list) and bool(value) and all(isinstance(s, str) and s for s in value)


def _parse_memory(memory, model):
    from fsdp_turbo.fsdp_turbo_config import MemoryConfig, SwapActivationPlanConfig

    allowed = {"recompute_plan", "op_replay_scopes", "swap_plan", "swap_activation_plan"}
    if not isinstance(memory, dict) or set(memory) - allowed:
        raise ValueError(f"Supported Turbo memory fields: {sorted(allowed)}.")
    offload = model.accelerator.offload_config
    if offload.enable_activation or offload.enable_async_activation:
        raise ValueError("Turbo memory conflicts with VeOmni activation offload.")
    memory = dict(memory)
    stash = memory.pop("swap_activation_plan", None)
    if stash is not None:
        if not isinstance(stash, dict) or stash.get("impl", "stash") != "stash":
            raise ValueError("Turbo swap_activation_plan requires impl=stash.")
        stash = SwapActivationPlanConfig(**{"impl": "stash", **stash})
    plan = memory.pop("recompute_plan", None)
    if isinstance(plan, list):
        plan = {"apply_modules": plan}
    if plan is None and stash is None:
        raise ValueError("Turbo memory requires recompute_plan or swap_activation_plan.")
    if plan is not None and (not isinstance(plan, dict) or not _patterns(plan.get("apply_modules"))):
        raise ValueError("Turbo memory requires a non-empty recompute_plan.apply_modules list.")
    if "op_replay_scopes" in memory or "op_replay_scopes" in (plan or {}):
        scopes = memory.get("op_replay_scopes", (plan or {}).get("op_replay_scopes"))
        if not isinstance(scopes, list) or not scopes:
            raise ValueError("op_replay_scopes must be a non-empty list.")
        for scope in scopes:
            if not isinstance(scope, dict) or not _patterns(scope.get("apply_modules")):
                raise ValueError("Each replay scope requires apply_modules.")
            if scope.get("cache_ops") is not None and not _patterns(scope["cache_ops"]):
                raise ValueError("cache_ops must be a non-empty list of dispatcher names.")
    return MemoryConfig(
        recompute=plan is not None,
        recompute_plan=plan,
        swap_activation=stash is not None,
        swap_activation_plan=stash,
        **memory,
    )


def _parse_config(model: ModelArguments) -> "FSDPTurboConfig":
    try:
        from fsdp_turbo.fsdp_turbo_config import FSDPTurboConfig, MemoryConfig, QuantizationConfig
    except ModuleNotFoundError as exc:
        if exc.name != "fsdp_turbo":
            raise
        raise ImportError("model.fsdp_turbo requires FSDPTurbo. See docs/key_features/fsdp_turbo.md.") from exc

    raw = model.fsdp_turbo
    if not isinstance(raw, dict):
        raise ValueError("model.fsdp_turbo must be a mapping.")
    if set(raw) <= _QUANT_FIELDS:
        raw = {"quantization_plan": raw}
    unknown = set(raw) - {"quantization_plan", "quantization", "memory"}
    if unknown:
        raise ValueError(f"Unsupported model.fsdp_turbo fields: {sorted(unknown)}.")
    if model.accelerator.fsdp_config.fsdp_mode == "hyper_fsdp2" or model.optimizer.type == "hyper_muon":
        raise ValueError("FSDPTurbo cannot be combined with HyperParallel.")
    if model.accelerator.torch_compile.enable:
        raise ValueError("FSDPTurbo requires torch_compile.enable=false.")
    memory = _parse_memory(raw["memory"], model) if "memory" in raw else MemoryConfig()
    quantization = QuantizationConfig(quantization_plan=_parse_quantization(raw, model))
    return FSDPTurboConfig(memory=memory, quantization=quantization)


def _replay_candidates(model, plan):
    from fsdp_turbo.utils.str_match import module_name_match

    named = list(model.named_modules())
    covered = set()
    for pattern in plan.apply_modules:
        matches = [module for name, module in named if module_name_match(pattern, name)]
        if not matches:
            # Methods can call modules outside their owner's subtree.
            return named
        covered.update(child for module in matches for child in module.modules())
    return [(name, module) for name, module in named if module in covered]


class FSDPTurboRuntime(VeOmniModelRuntime):
    """Apply Turbo features around the training model's native parallelization step."""

    def __init__(
        self,
        args: ModelArguments,
        model_name: str = "base",
        *,
        train: TrainingArguments,
        turbo_config: "FSDPTurboConfig",
        device: "Device | None" = None,
    ):
        self.memory = turbo_config.memory
        self.quantization_plan = turbo_config.quantization.quantization_plan
        self._training_device = device
        self._resources = ExitStack()
        self.swap_manager = None
        try:
            super().__init__(args, model_name=model_name, train=train)
        except BaseException:
            self.close()
            raise

    def _build_parallelized_model(self) -> None:
        if self.model is None:
            # DiT offline embedding only builds the condition model.
            return super()._build_parallelized_model()
        experts = self.pre_shard(self.model)
        super()._build_parallelized_model()
        self.post_shard(self.unwrapped_module, experts)

    def pre_shard(self, model: nn.Module) -> list[nn.Module]:
        """Convert unsharded weights after freeze/LoRA and before VeOmni parallelization."""
        experts = self._apply_quantization(model) if self.quantization_plan.quant_recipe is not None else []
        if not experts and (self.memory.recompute or self.memory.swap_activation):
            self._apply_memory(model)
        return experts

    def post_shard(self, model: nn.Module, experts: list[nn.Module]) -> None:
        """Use the final expert dispatcher as the inner forward of any replay zone."""
        if not experts:
            return
        from fsdp_turbo.distributed.expert_parallel.expert_parallel import install_ep_forwards
        from fsdp_turbo.fsdp_turbo_config import EPPlanConfig

        state = get_parallel_state()
        # CPU offload can put the parameters on the host between FSDP forwards.
        device = self._training_device or experts[0].gate_up_proj.device
        install_ep_forwards(
            experts,
            ep_group=state.ep_group if state.ep_enabled else None,
            device=device,
            plan=EPPlanConfig(dispatcher="all2all", use_fused_ops=device.type == "npu", use_swiglu=True),
            quantization_options={"enable_lp_all_gather": False, "fsdp_world_size": 1, "weight_quant_fn": None},
        )
        if self.memory.recompute or self.memory.swap_activation:
            self._apply_memory(model)

    def _apply_quantization(self, model: nn.Module) -> list[nn.Module]:
        from fsdp_turbo.quantization import apply_quantization_plan

        plan = self.quantization_plan
        apply_quantization_plan(model, plan, efsdp_size=1, weight_quant_fn=None)
        if "quantize.linear.mx" in plan.converters and not any(
            isinstance(module, nn.Linear) and getattr(module, "_quant_config", None) is not None
            for module in model.modules()
        ):
            raise ValueError("MX Linear matched no projections. Check quant_apply_modules and projection sizes.")
        if not any(name.startswith("quantize.moe.") for name in plan.converters):
            return []
        experts = []
        for name, module in model.named_modules():
            if getattr(module, "_quant_config", None) is None or not callable(
                getattr(module, "experts_forward", None)
            ):
                continue
            if not hasattr(module, "gate_up_proj") or not hasattr(module, "down_proj"):
                raise ValueError(f"Quantized experts {name!r} require merged gate_up_proj and down_proj weights.")
            experts.append(module)
        if not experts:
            raise ValueError("MoE quantization matched no expert modules. Check quant_apply_modules.")
        return experts

    def _apply_memory(self, model: nn.Module) -> None:
        from fsdp_turbo.memory.act_stash.act_stash import ActStashHooks, apply_act_stash_modules
        from fsdp_turbo.memory.op_replay.op_replay import build_op_replay_context_fn
        from fsdp_turbo.memory.recompute.recompute import recompute_modules
        from fsdp_turbo.memory.swap.swap_manager import SwapManager
        from fsdp_turbo.utils.device import accelerator_scope

        plan = self.memory.recompute_plan
        scopes = self.memory.op_replay_scopes
        if scopes or self.memory.swap_activation or (self.memory.recompute and plan.swap_inputs):
            self._resources.enter_context(accelerator_scope(get_torch_device()))
            self.swap_manager = SwapManager(self.memory.swap_plan)
            self._resources.callback(self.swap_manager.close)
        context_fn = None
        if scopes:
            context_fn = build_op_replay_context_fn(
                model,
                scopes,
                use_reentrant=False,
                op_cache=self.swap_manager.get_cache("op_replay"),
                candidates=_replay_candidates(model, plan),
            )
        if self.memory.recompute:
            input_context = nullcontext
            if plan.swap_inputs:
                input_context = partial(ActStashHooks, self.swap_manager.get_cache("act_stash"))
            recompute_modules(
                model,
                plan,
                context_fn_factory=lambda _: context_fn,
                reject_nested=True,
                input_context=input_context,
            )
        if self.memory.swap_activation:
            apply_act_stash_modules(
                model,
                self.memory.swap_activation_plan.apply_modules,
                self.swap_manager.get_cache("act_stash"),
            )

    def close(self) -> None:
        """Release SwapCore resources and restore the process accelerator."""
        self.swap_manager = None
        self._resources.close()


class TurboBaseTrainer(BaseTrainer):
    """Select the Turbo runtime and manage its step and exit lifecycle."""

    def __init__(self, args: VeOmniArguments):
        self.args = args
        self._turbo_config = _parse_config(args.model)
        plan = self._turbo_config.quantization.quantization_plan
        balance = getattr(args.train, "moe_ep_load_balance", None)
        if balance and balance.enabled and any(name.startswith("quantize.moe.") for name in plan.converters or ()):
            raise ValueError("Turbo MoE replaces the expert dispatcher and cannot use train.moe_ep_load_balance.")
        self._turbo_runtime: FSDPTurboRuntime | None = None
        self._model_args = args.model
        if self._turbo_config.memory.recompute:
            # Disable both HF checkpointing and SAC only for this training model.
            self._model_args = copy(args.model)
            accelerator = self._model_args.accelerator = copy(args.model.accelerator)
            gc = accelerator.gradient_checkpointing = copy(accelerator.gradient_checkpointing)
            gc.enable = gc.debug = False

    def _setup(self, args):
        effective = copy(args)
        effective.model = self._model_args
        return super()._setup(effective)

    def _build_model_runtime(
        self, model_name: str = "base", *, runtime_cls: type[VeOmniModelRuntime] = VeOmniModelRuntime
    ) -> FSDPTurboRuntime:
        turbo_cls = FSDPTurboRuntime
        if runtime_cls is not VeOmniModelRuntime:
            # Keep the task runtime's overrides in the super() chain without importing other modalities.
            class TaskTurboRuntime(FSDPTurboRuntime, runtime_cls):
                pass

            turbo_cls = TaskTurboRuntime
        self._turbo_runtime = turbo_cls(
            self._model_args,
            model_name=model_name,
            train=self.args.train,
            turbo_config=self._turbo_config,
            device=getattr(self, "device", None),
        )
        return self._turbo_runtime

    @property
    def swap_manager(self) -> "SwapManager | None":
        return self._turbo_runtime.swap_manager if self._turbo_runtime is not None else None

    def on_step_end(self, *args, **kwargs):
        """Finish the shared cache iteration before checkpoint and evaluation callbacks."""
        if self.swap_manager is not None:
            self.swap_manager.step_end()
        super().on_step_end(*args, **kwargs)

    def close(self) -> None:
        """Release the training runtime even when the outer trainer owns it (DPO)."""
        if self._turbo_runtime is not None:
            self._turbo_runtime.close()
            self._turbo_runtime = None

    def destroy_distributed(self):
        from ..checkpoint.dcp_checkpointer import DistributedCheckpointer

        try:
            DistributedCheckpointer.wait_for_pending_save()
        finally:
            self.close()
        super().destroy_distributed()
