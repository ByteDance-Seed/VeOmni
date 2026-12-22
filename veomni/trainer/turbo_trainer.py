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
    from fsdp_turbo.fsdp_turbo_config import MemoryConfig, QuantizeConfig
    from fsdp_turbo.memory.swap.swap_manager import SwapManager
    from torch import device as Device


def _validate_compatibility(args: VeOmniArguments, memory: "MemoryConfig", plan: "QuantizeConfig") -> None:
    """Check the Turbo features against VeOmni's execution and sharding choices."""
    model = args.model
    accelerator = model.accelerator
    fsdp = accelerator.fsdp_config
    if fsdp.fsdp_mode == "hyper_fsdp2" or model.optimizer.type == "hyper_muon":
        raise ValueError("FSDPTurbo cannot be combined with HyperParallel.")
    if accelerator.torch_compile.enable:
        raise ValueError("FSDPTurbo requires torch_compile.enable=false.")
    if memory.chunk_batch or memory.chunk_loss or memory.mm_merge_chunk_tokens or memory.swap_backend != "local":
        raise ValueError("VeOmni supports Turbo recompute and local SwapCore only.")
    if memory.swap_activation and memory.swap_activation_plan.impl != "stash":
        raise ValueError("Turbo swap_activation_plan requires impl=stash.")
    offload = accelerator.offload_config
    if (memory.recompute or memory.swap_activation) and (offload.enable_activation or offload.enable_async_activation):
        raise ValueError("Turbo memory conflicts with VeOmni activation offload.")

    if plan.quant_recipe is None:
        return
    if plan.enable_fsdp_low_precision_all_gather:
        raise ValueError("VeOmni uses jit_quant. Set enable_fsdp_low_precision_all_gather=false.")
    if plan.fsdp_world_size != 1 or plan.quant_gmm or plan.gemm_gradient_accumulation_fusion:
        raise ValueError(
            "VeOmni does not support Turbo sharding overrides, quant_gmm or gradient accumulation fusion."
        )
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
    converters = plan.converters
    ops = model.ops_implementation
    if any(c.startswith("quantize.linear.") for c in converters):
        for key in ("linear_implementation", "gated_mlp_implementation"):
            if set(OpsSelection.from_config_value(getattr(ops, key)).all_impls()) - {None, "eager"}:
                raise ValueError(f"Turbo Linear requires {key}=eager or unset.")
    if any(c.startswith("quantize.moe.") for c in converters):
        impls = OpsSelection.from_config_value(ops.moe_implementation).all_impls()
        if set(impls) & {"qat", "deepgemm", "torchao", "torchao_ascend", "turbo"}:
            raise ValueError("Turbo MoE cannot be combined with a quantizing moe_implementation.")
        balance = getattr(args.train, "moe_ep_load_balance", None)
        if balance and balance.enabled:
            raise ValueError("Turbo MoE replaces the expert dispatcher and cannot use train.moe_ep_load_balance.")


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
        memory: "MemoryConfig",
        quantization_plan: "QuantizeConfig",
        device: "Device | None" = None,
    ):
        self.memory = memory
        self.quantization_plan = quantization_plan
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
        try:
            from fsdp_turbo.fsdp_turbo_config import load_feature_config
        except ModuleNotFoundError as exc:
            if exc.name != "fsdp_turbo":
                raise
            raise ImportError("model.fsdp_turbo requires FSDPTurbo. See docs/key_features/fsdp_turbo.md.") from exc

        self.args = args
        self.memory, quantization = load_feature_config(args.model.fsdp_turbo)
        self.quantization_plan = quantization.quantization_plan
        _validate_compatibility(args, self.memory, self.quantization_plan)
        self._turbo_runtime: FSDPTurboRuntime | None = None
        self._model_args = args.model
        if self.memory.recompute:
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
            memory=self.memory,
            quantization_plan=self.quantization_plan,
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
