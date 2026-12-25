# Copyright (c) Meta Platforms, Inc. and affiliates.
# This software may be used and distributed according to the terms of the Llama 2 Community License Agreement.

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

from collections import defaultdict
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed._tensor import DTensor, Shard
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    _get_fqns,
    get_optimizer_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.checkpoint.stateful import Stateful
from torch.optim import AdamW
from torch.optim.optimizer import Optimizer

from ..distributed.parallel_state import get_parallel_state
from ..utils import logging
from .adafactor import DistributedAdafactor
from .muon import DistributedMuon, infer_head_block_counts, split_muon_adamw_params


if TYPE_CHECKING:
    from ..arguments import OptimizerConfig


_EP_LOCAL_STEP_SUFFIX = ".__ep_step"
_EP_SHARED_STEP_SUFFIX = ".__ep_step_shared"


def _collect_ep_replicated_lora_param_ids(model: "nn.Module") -> set[int]:
    """Return ``id(p)`` of every LoRA Parameter that is *replicated* across the EP mesh.

    ``LoraSharedExperts`` (Mode 2) wraps a MoE experts module so that its
    extra LoRA tensors live alongside the EP-sharded base experts inside the
    same module. ``build_parallelize_model`` therefore pulls the LoRA
    parameters into the inner ``fully_shard(..., mesh=ep_fsdp, Shard(1))``
    wrap together with the base ``gate_up_proj`` / ``down_proj``. From the
    optimizer's point of view they look like "ep params" (their DTensor
    mesh has ``ep_fsdp`` as a dim) and the ExtraParallel-aware grad clipper
    would all-reduce their squared norms across the ``ep`` group — which
    is correct for the EP-sliced base experts but **double-counts** the
    shared LoRA whose values are identical on every EP rank (they are
    replicated by construction; ``LoraSharedExperts._ensure_ep_grad_sync_hooks``
    keeps their gradients in lock-step across the EP group).

    Excluding these param ids from the ``"ep"`` optimizer/clip-grad-norm
    bucket and putting them in the ``"non_extra_parallel"`` bucket gives
    the right semantics: gradients still get cross-EP-summed (by the
    LoraSharedExperts hook), the optimizer steps consistently on every
    rank, and ``clip_grad_norm`` only reduces them across the FSDP mesh
    (not the EP mesh) so the norm is computed once.

    Detection by class name (``LoraSharedExperts``) so this stays free of
    a circular import (``veomni.lora.moe_layers`` already imports from
    ``veomni.distributed.parallel_state``).

    Call-order requirement
    ----------------------
    Must run after FSDP wrapping has converted params to DTensors, hence
    after :func:`build_parallelize_model`. Otherwise the snapshotted
    ``id(p)`` values point at the pre-wrap ``nn.Parameter`` objects, which
    get replaced by new DTensor-backed parameters when ``fully_shard``
    rewraps the wrapper module -- the snapshot then goes stale (Python may
    reuse those addresses for unrelated objects, causing false positives
    in :func:`extra_parallel_fsdp2_clip_grad_norm`).

    ``id(p)`` stability after this point is guaranteed because
    ``build_optimizer`` populates ``model._extra_parallel_param_groups``
    from the same post-wrap Parameter objects in the same call, and those
    lists hold long-lived references that prevent garbage collection.
    """
    from torch.distributed._tensor import DTensor

    out: set[int] = set()
    for mod in model.modules():
        # Walk the MRO so we still match after FSDP2's ``fully_shard`` rebases the
        # class to ``FSDPLoraSharedExperts(LoraSharedExperts, FSDPModule)``
        # (see torch's ``_fully_shard``); a bare ``__class__.__name__`` check
        # would silently skip every wrapper post-FSDP.
        if any(b.__name__ == "LoraSharedExperts" for b in type(mod).__mro__):
            for n, p in mod.named_parameters(recurse=True):
                if not p.requires_grad:
                    continue
                # A plain ``nn.Parameter`` here used to mean "build_optimizer ran
                # before build_parallelize_model" -- a real misuse, because the
                # snapshot would be stale the moment FSDP2 rewrapped the module.
                # Under ``extra_parallel_only`` there is no wrap to wait for, so
                # these stay plain tensors by design and the snapshot is already
                # final. Distinguish the two by asking whether the model was
                # wrapped at all, rather than by the parameter's type.
                if not isinstance(p, DTensor) and getattr(get_parallel_state(), "extra_parallel_only", False):
                    out.add(id(p))
                    continue
                assert isinstance(p, DTensor), (
                    f"_collect_ep_replicated_lora_param_ids: LoRA param {n!r} on a "
                    f"LoraSharedExperts wrapper is not a DTensor -- call "
                    f"build_parallelize_model before build_optimizer so FSDP2 has "
                    f"converted these params to DTensors before we snapshot id(p)."
                )
                out.add(id(p))
    return out


logger = logging.get_logger(__name__)


def filter_empty_param_groups(
    param_groups: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Drop param groups with no trainable parameters.

    VLM trainers pass separate vit/backbone groups; when vit is frozen the vit
    group is empty. PyTorch DCP only persists optimizer state for non-empty
    groups, so keeping empty groups breaks resume (KeyError: 'betas' on
    optimizer.step() after set_optimizer_state_dict).

    ``params`` may be a generator/iterator. We materialize it into a list so
    that (a) an empty iterator is detected correctly (``bool(generator)`` is
    always True regardless of contents) and (b) it is not exhausted before the
    optimizer consumes it. Frozen params (``requires_grad=False``) are dropped
    too: they never receive optimizer state, so a group containing only frozen
    params is effectively empty and would hit the same resume ``KeyError``.
    Non-empty groups are returned as shallow copies with the filtered
    ``params`` list.
    """
    total = 0
    non_empty: List[Dict[str, Any]] = []
    for group in param_groups:
        total += 1
        params = group.get("params")
        if params is None:
            continue
        params_list = [p for p in params if getattr(p, "requires_grad", True)]
        if not params_list:
            continue
        new_group = dict(group)
        new_group["params"] = params_list
        non_empty.append(new_group)
    if len(non_empty) < total:
        logger.info_rank0(
            "Dropped %d empty optimizer param group(s) before optimizer construction.",
            total - len(non_empty),
        )
    return non_empty


# https://github.com/meta-llama/llama-recipes/blob/v0.0.4/src/llama_recipes/policies/anyprecision_optimizer.py
class AnyPrecisionAdamW(Optimizer):
    def __init__(
        self,
        params,
        lr=1e-3,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.0,
        use_kahan_summation=True,
        momentum_dtype=torch.bfloat16,
        variance_dtype=torch.bfloat16,
        compensation_buffer_dtype=torch.bfloat16,
    ):
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "use_kahan_summation": use_kahan_summation,
            "momentum_dtype": momentum_dtype,
            "variance_dtype": variance_dtype,
            "compensation_buffer_dtype": compensation_buffer_dtype,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        """
        Performs a single optimization step.

        Args:
            closure (callable, optional): A closure that reevaluates the model and returns the loss.
        """

        if closure is not None:
            with torch.enable_grad():
                closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            eps = group["eps"]
            use_kahan_summation = group["use_kahan_summation"]

            momentum_dtype = group["momentum_dtype"]
            variance_dtype = group["variance_dtype"]
            compensation_buffer_dtype = group["compensation_buffer_dtype"]
            for p in group["params"]:
                if p.grad is None:
                    continue

                if p.grad.is_sparse:
                    raise RuntimeError("AnyPrecisionAdamW does not support sparse gradients.")

                state = self.state[p]
                # State initialization
                if len(state) == 0:
                    state["step"] = torch.tensor(0.0)

                    # momentum - EMA of gradient values
                    state["exp_avg"] = torch.zeros_like(p, dtype=momentum_dtype)

                    # variance uncentered - EMA of squared gradient values
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=variance_dtype)

                    # optional Kahan summation - accumulated error tracker
                    if use_kahan_summation:
                        state["compensation"] = torch.zeros_like(p, dtype=compensation_buffer_dtype)

                # Main processing
                # update the steps for each param group update
                state["step"] += 1
                step = state["step"]

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                grad = p.grad

                if weight_decay:  # weight decay, AdamW style
                    p.data.mul_(1 - lr * weight_decay)

                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)  # update momentum
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)  # update uncentered variance

                bias_correction1 = 1 - beta1**step  # adjust using bias1
                step_size = lr / bias_correction1

                denom_correction = (1 - beta2**step) ** 0.5  # adjust using bias2 and avoids math import
                centered_variance = (exp_avg_sq.sqrt() / denom_correction).add_(eps, alpha=1)

                if use_kahan_summation:  # lr update to compensation
                    compensation = state["compensation"]
                    compensation.addcdiv_(exp_avg, centered_variance, value=-step_size)

                    # update weights with compensation (Kahan summation)
                    # save error back to compensation for next iteration
                    temp_buffer = p.detach().clone()
                    p.data.add_(compensation)
                    compensation.add_(temp_buffer.sub_(p.data))
                else:  # usual AdamW updates
                    p.data.addcdiv_(exp_avg, centered_variance, value=-step_size)


class MultiOptimizer(Optimizer, Stateful):
    """
    A container that handles multiple optimizers (for extra_parallel and non-extra_parallel parameters when extra_parallel+fsdp2 is enabled)

    Mapping of name -> torch.optim.Optimizer with convenience methods.
    Compatible with torch.distributed.checkpoint optimizer APIs that accept a Mapping.

    This class is needed for ExtraParallel+FSDP2 case because ExtraParallel and non-ExtraParallel param have different FSDP sharding dimension (dim-0 vs. dim-1)
    """

    def __init__(
        self,
        root_model: nn.Module,
        optimizers: dict,  # {"para_1": opt_1, "para_2": opt_2, ..., "parak": opt_k, "non_extra_parallel": opt_{k+1}}
        key_names: list[str],
    ):
        self.model = root_model
        self.optimizers_dict = optimizers
        self._is_multi_optimizer: bool = True
        self.key_names = key_names

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        groups: list[dict[str, Any]] = []
        for opt in self.optimizers_dict.values():
            groups.extend(opt.param_groups)
        return groups

    def step(self) -> None:
        for opt in self.optimizers_dict.values():
            opt.step()

    def zero_grad(self) -> None:
        for opt in self.optimizers_dict.values():
            opt.zero_grad()

    def state_dict(
        self,
    ) -> Dict[str, Any]:
        # get the flatten state dict for multi-optimizer
        merged: Dict[str, Any] = {}
        for name in self.key_names:
            opt = self.optimizers_dict.get(name)
            sd = get_optimizer_state_dict(self.model, opt, options=StateDictOptions(flatten_optimizer_state_dict=True))
            # check for key clashes before merging
            overlap = set(merged.keys()) & set(sd.keys())
            if overlap:
                raise KeyError(
                    f"Key clash detected while merging state dict for optimizer '{name}': {', '.join(sorted(overlap))}"
                )
            else:
                logger.info_rank0("No clashes when merging MultiOptimizer state dicts")
            merged.update(sd)

        return merged

    def _param_fqns(self) -> Dict[torch.nn.Parameter, List[str]]:
        return {param: sorted(_get_fqns(self.model, fqn)) for fqn, param in self.model.named_parameters()}

    def state_dict_for_load(self) -> Dict[str, Any]:
        """Dense flattened template for a DCP load.

        PyTorch's ``get_optimizer_state_dict`` initializes a fresh sub-optimizer
        by stepping zero gradients, which leaves synthetic AdamW state at
        ``step=1``.  Requested placeholders that are absent from the checkpoint
        must instead stay at step 0, so the first resumed step matches an
        uninterrupted first step.
        """
        empty_names = {name for name in self.key_names if not self.optimizers_dict.get(name).state}
        sd = self.state_dict()
        if empty_names:
            param_fqns = self._param_fqns()
            for name in empty_names:
                opt = self.optimizers_dict.get(name)
                for param_group in opt.param_groups:
                    for param in param_group["params"]:
                        for fqn in param_fqns[param]:
                            step_key = f"state.{fqn}.step"
                            if step_key in sd:
                                step = sd[step_key]
                                sd[step_key] = torch.zeros_like(step) if torch.is_tensor(step) else 0
        fqn2spec_info = getattr(self.model, "_fqn2spec_info", None) or {}
        for key in list(sd.keys()):
            if not (key.startswith("state.") and key.endswith(".step")):
                continue
            step = sd[key]
            fqn = key[len("state.") : -len(".step")]
            spec_info = fqn2spec_info.get(fqn)
            if spec_info is not None and isinstance(getattr(spec_info, "placement", None), Shard):
                # Integer steps (e.g. Adafactor) are saved as float32 metadata;
                # tensors keep their own dtype. Sentinels let old checkpoints
                # without this metadata keep the loaded scalar step.
                dtype = step.dtype if torch.is_tensor(step) else torch.float32
                device = step.device if torch.is_tensor(step) else torch.device("cpu")
                sd[f"state.{fqn}{_EP_LOCAL_STEP_SUFFIX}"] = torch.full((1,), -1, dtype=dtype, device=device)
                sd[f"state.{fqn}{_EP_SHARED_STEP_SUFFIX}"] = torch.full((), -1, dtype=dtype, device=device)
        return sd

    def _dense_state_template(self, opt) -> Dict[str, Any]:
        """Build a dense flattened template without mutating the live optimizer."""
        saved_attrs = {}
        for attr in (
            "state",
            "_host_states",
            "_device_states",
            "_device_shells",
            "_swap_in_events",
            "_pending_free",
        ):
            if hasattr(opt, attr):
                saved_attrs[attr] = getattr(opt, attr)
        saved_grads = {p: p.grad for group in opt.param_groups for p in group["params"]}
        saved_lrs = [(group, "lr" in group, group.get("lr")) for group in opt.param_groups]
        try:
            opt.state = defaultdict(dict)
            for attr in ("_host_states", "_device_states", "_device_shells", "_swap_in_events"):
                if attr in saved_attrs:
                    setattr(opt, attr, {})
            if "_pending_free" in saved_attrs:
                opt._pending_free = []
            for p in saved_grads:
                p.grad = None
            return get_optimizer_state_dict(
                self.model, opt, options=StateDictOptions(flatten_optimizer_state_dict=True)
            )
        finally:
            for attr, value in saved_attrs.items():
                setattr(opt, attr, value)
            for p, grad in saved_grads.items():
                p.grad = grad
            # PyTorch's _init_optim_state zeroes each LR until step() returns;
            # restore them even when step() raised partway through.
            for group, has_lr, lr in saved_lrs:
                if has_lr:
                    group["lr"] = lr
                else:
                    group.pop("lr", None)

    def _complete_extra_parallel_state(
        self,
        opt,
        sd: Dict[str, Any],
        param_fqns: Dict[torch.nn.Parameter, List[str]],
        fqn2spec_info: Dict[str, Any],
        parallel_state,
    ) -> Dict[str, Any]:
        """Fill zero chunks for ExtraParallel shards whose local optimizer has no state."""
        if parallel_state is None or not dist.is_initialized():
            return sd
        para_names = set()
        for param_group in opt.param_groups:
            for param in param_group["params"]:
                for fqn in param_fqns[param]:
                    spec_info = fqn2spec_info.get(fqn)
                    if spec_info is not None and isinstance(getattr(spec_info, "placement", None), Shard):
                        para_names.add(spec_info.para_name)
        if len(para_names) != 1:
            return sd
        para_name = next(iter(para_names))
        get_group = getattr(parallel_state, "extra_parallel_flat_group", None)
        if get_group is None:
            return sd
        group = get_group(para_name)
        if group is None or dist.get_world_size(group) <= 1:
            return sd

        local_keys = {key for key in sd if key.startswith("state.")}
        local_steps = {}
        for key in local_keys:
            if not key.endswith(".step"):
                continue
            value = sd[key]
            local_steps[key] = float(value.detach().item()) if isinstance(value, torch.Tensor) else float(value)
        gathered = [None] * dist.get_world_size(group)
        dist.all_gather_object(gathered, (local_keys, local_steps), group=group)
        all_keys = [item[0] for item in gathered]
        all_steps = [item[1] for item in gathered]
        global_keys = set().union(*all_keys)
        missing = global_keys - local_keys
        template = None
        if missing:
            template = self._dense_state_template(opt)
            for key in sorted(missing):
                value = template.get(key)
                # Replicated scalars (e.g. AdamW's ``step``) need no per-rank shard;
                # only tensor moments are sharded and need a zero chunk.
                if isinstance(value, torch.Tensor) and value.ndim > 0:
                    sd[key] = torch.zeros_like(value)

        # Keep each EP shard's step counter in checkpoint-only metadata: shared
        # counters use a replicated scalar (shape independent of EP size, so
        # resharding an equal-counter checkpoint keeps working), while diverging
        # counters use a sharded 1-element tensor per rank.
        for key in sorted(global_keys):
            if not (key.startswith("state.") and key.endswith(".step")):
                continue
            fqn = key[len("state.") : -len(".step")]
            values = [steps.get(key) for steps in all_steps]
            if all(value is not None for value in values) and len(set(values)) == 1:
                local_step = sd.get(key)
                if isinstance(local_step, torch.Tensor):
                    shared_step = local_step.detach().reshape(()).clone()
                else:
                    shared_step = torch.tensor(values[0], dtype=torch.float32)
                sd[f"state.{fqn}{_EP_SHARED_STEP_SUFFIX}"] = shared_step
                continue
            local_step = sd.get(key)
            if isinstance(local_step, torch.Tensor):
                step_tensor = local_step.detach().reshape(1).clone()
            elif local_step is not None:
                step_tensor = torch.tensor([local_step], dtype=torch.float32)
            else:
                template_value = template.get(key) if template is not None else None
                dtype = template_value.dtype if isinstance(template_value, torch.Tensor) else torch.float32
                step_tensor = torch.zeros(1, dtype=dtype)
            sd[f"state.{fqn}{_EP_LOCAL_STEP_SUFFIX}"] = step_tensor
        return sd

    def _sparse_state_dict(
        self,
        parallel_state=None,
    ) -> Dict[str, Any]:
        """Return a flattened optimizer state dict without materializing state.

        Unlike ``state_dict()``, this skips the moments of sub-optimizers whose
        ``.state`` is still empty.  PyTorch's ``get_optimizer_state_dict`` would
        otherwise call ``_init_optim_state`` and synthesize default state for
        every parameter owned by that sub-optimizer (e.g. an unused MoE expert
        on this rank), bloating the checkpoint.  Their param-group metadata is
        still emitted so a resumed run restores the scheduled learning rate
        before their first gradient arrives.
        """
        merged: Dict[str, Any] = {}
        param_fqns: Optional[Dict[torch.nn.Parameter, List[str]]] = None
        fqn2spec_info = getattr(self.model, "_fqn2spec_info", None) or {}
        for name in self.key_names:
            opt = self.optimizers_dict.get(name)
            if not opt.state:
                if param_fqns is None:
                    param_fqns = self._param_fqns()
                sd: Dict[str, Any] = {}
                for param_group in opt.param_groups:
                    group_fields = {k: v for k, v in param_group.items() if k != "params"}
                    for param in param_group["params"]:
                        for fqn in param_fqns[param]:
                            for key, value in group_fields.items():
                                sd[f"param_groups.{fqn}.{key}"] = value
            else:
                sd = get_optimizer_state_dict(
                    self.model, opt, options=StateDictOptions(flatten_optimizer_state_dict=True)
                )
            if param_fqns is None:
                param_fqns = self._param_fqns()
            sd = self._complete_extra_parallel_state(opt, sd, param_fqns, fqn2spec_info, parallel_state)
            overlap = set(merged.keys()) & set(sd.keys())
            if overlap:
                raise KeyError(
                    f"Key clash detected while merging state dict for optimizer '{name}': {', '.join(sorted(overlap))}"
                )
            else:
                logger.info_rank0("No clashes when merging MultiOptimizer state dicts")
            merged.update(sd)

        return merged

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        # Feed the same merged flattened dict to each sub-optimizer; PyTorch will
        # pick out only the entries for parameters that belong to that optimizer.
        for name in self.key_names:
            opt = self.optimizers_dict.get(name)
            set_optimizer_state_dict(
                self.model,
                opt,
                optim_state_dict=state_dict,
                options=StateDictOptions(flatten_optimizer_state_dict=True),
            )

    def register_step_pre_hook(self, hook):
        return [opt.register_step_pre_hook(hook) for opt in self.optimizers_dict.values()]

    def __len__(self) -> int:
        return len(self.optimizers_dict)


def _should_build_extra_parallel_aware(model: "nn.Module") -> bool:
    ps = get_parallel_state()
    if ps.dp_mode == "fsdp2" and ps.any_extra_parallel_enabled:
        return True

    return False


def _make_param_groups_for_subset(
    model: "nn.Module",
    params: Iterable[torch.nn.Parameter],
    weight_decay: float,
    no_decay_modules: Optional[List[str]] = None,
    no_decay_params: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    decay_param_names = set(get_parameter_names(model, no_decay_modules, no_decay_params))
    name_by_param = {p: n for n, p in model.named_parameters()}
    params = [p for p in params if p.requires_grad]
    decayed = [p for p in params if name_by_param.get(p) in decay_param_names]
    undecayed = [p for p in params if name_by_param.get(p) not in decay_param_names]
    groups: List[Dict[str, Any]] = []
    if decayed:
        groups.append({"params": decayed, "weight_decay": weight_decay})
    if undecayed:
        groups.append({"params": undecayed, "weight_decay": 0.0})
    return groups


# adapted from https://github.com/huggingface/transformers/blob/v4.49.0/src/transformers/trainer_pt_utils.py#L1123
def get_parameter_names(model, forbidden_layer_types, forbidden_param_names):
    forbidden_layer_types = [] if forbidden_layer_types is None else forbidden_layer_types
    forbidden_param_names = [] if forbidden_param_names is None else forbidden_param_names
    result = []
    for name, child in model.named_children():
        child_params = get_parameter_names(child, forbidden_layer_types, forbidden_param_names)
        result += [
            f"{name}.{n}"
            for n in child_params
            if child.__class__.__name__ not in forbidden_layer_types
            and not any(forbidden in f"{name}.{n}".lower() for forbidden in forbidden_param_names)
        ]

    result += [
        k for k in model._parameters.keys() if not any(forbidden in k.lower() for forbidden in forbidden_param_names)
    ]
    return result


def _collect_muon_kwargs(optimizer_cfg: "OptimizerConfig") -> Dict[str, Any]:
    """Pull Muon-specific hyperparameters out of ``OptimizerConfig``.

    ``lr`` is forwarded unresolved (``None`` when unset) so that the Muon-vs-AdamW
    LR policy lives in one place, ``_build_muon_with_adamw``. It is coerced here
    because YAML resolves exponent literals without a decimal point (``3e-4``) to
    a string, which would otherwise reach the LR scheduler untouched.
    """
    return {
        "lr": None if optimizer_cfg.muon_lr is None else float(optimizer_cfg.muon_lr),
        "momentum": optimizer_cfg.muon_momentum,
        "nesterov": optimizer_cfg.muon_nesterov,
        "weight_decay": optimizer_cfg.muon_weight_decay,
        "ns_steps": optimizer_cfg.muon_ns_steps,
        "ns_coefficients": tuple(optimizer_cfg.muon_ns_coefficients),
        "eps": optimizer_cfg.muon_eps,
        "adjust_lr_fn": optimizer_cfg.muon_adjust_lr_fn,
        "ns_implementation": optimizer_cfg.muon_ns_implementation,
        "gram_ns_reset_iterations": tuple(optimizer_cfg.muon_gram_ns_reset_iterations),
        # Resolved against the model in _build_muon_with_adamw, not ctor kwargs.
        "head_group_size": int(optimizer_cfg.muon_head_group_size),
        "head_split_modules": tuple(optimizer_cfg.muon_head_split_modules),
        # NS workspace bound; only meaningful on the muon_expert_zero_comm path.
        "expert_ns_max_experts": int(optimizer_cfg.muon_expert_ns_max_experts),
        # Surface for startup summary only; not a DistributedMuon ctor kwarg.
        "expert_zero_comm": bool(optimizer_cfg.muon_expert_zero_comm),
    }


def _collect_extra_parallel_specs(model: "nn.Module") -> Dict[int, Any]:
    """Map post-wrap ``id(param)`` to its ``SpecInfo`` (``fully_shard`` strips attrs off params)."""
    fqn2spec_info = getattr(model, "_fqn2spec_info", None)
    if not fqn2spec_info:
        return {}
    return {id(p): fqn2spec_info[fqn] for fqn, p in model.named_parameters() if fqn in fqn2spec_info}


def _build_adafactor(
    param_groups: Sequence[Dict[str, Any]],
    lr: float,
    weight_decay: float,
    *,
    model: Optional["nn.Module"] = None,
) -> DistributedAdafactor:
    extra_parallel_specs = _collect_extra_parallel_specs(model) if model is not None else None
    return DistributedAdafactor(
        param_groups,
        lr=lr,
        eps=(1e-30, 1e-3),
        clip_threshold=1.0,
        decay_rate=-0.8,
        beta1=None,
        weight_decay=weight_decay,
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
        extra_parallel_specs=extra_parallel_specs,
    )


def _build_state_offload_optimizer(
    optimizer_type: str,
    param_groups: Sequence[Dict[str, Any]],
    *,
    lr: float,
    betas: Tuple[float, float],
    eps: float,
    weight_decay: float,
    optimizer_config: Optional["OptimizerConfig"],
) -> "Optimizer":
    """Build the optimizer whose moment states live in host buffers.

    ``model.optimizer.state_offload='cpu'`` is a placement choice, not an algorithm: the
    algorithm dispatch lives here, so a new offloadable algorithm is one branch
    rather than one helper per algorithm. Muon is handled in
    ``_build_muon_with_adamw`` instead: its momentum is one buffer per parameter
    with its own step schedule, so it shares ``HostStateMixin`` but not the
    ``SwapAdamW`` loop.
    """
    if optimizer_type == "adamw":
        from .swap_adamw import SwapAdamW

        return SwapAdamW(
            param_groups,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            device_memory_fraction=(
                0.8 if optimizer_config is None else optimizer_config.state_offload_device_memory_fraction
            ),
            pin_memory=True if optimizer_config is None else optimizer_config.state_offload_pin_memory,
        )
    else:
        raise ValueError(
            "model.optimizer.state_offload='cpu' is only supported for type='adamw' or 'muon'; "
            f"got type={optimizer_type!r}."
        )


def build_optimizer(
    model: "nn.Module",
    lr: float = 1e-3,
    betas: Tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    weight_decay: float = 1e-2,
    fused: bool = False,
    optimizer_type: str = "adamw",
    param_groups: Optional[Sequence[Dict[str, Any]]] = None,
    no_decay_modules: Optional[List[str]] = None,
    no_decay_params: Optional[List[str]] = None,
    muon_kwargs: Optional[Dict[str, Any]] = None,
    optimizer_config: Optional["OptimizerConfig"] = None,
) -> "torch.optim.Optimizer":
    """Build the optimizer.

    ``optimizer_config`` lets callers hand over the whole ``OptimizerConfig`` so
    that optimizer-specific knobs (currently Muon's ``muon_*`` fields and
    ``state_offload='cpu'``'s ``state_offload_device_memory_fraction``/``state_offload_pin_memory``)
    are read here rather than unpacked by every trainer. It does *not* supply
    ``lr``, ``weight_decay`` or the ``no_decay_*`` lists — those stay explicit
    arguments, because callers such as the VLM trainer drive the AdamW side from
    their own param groups. Each caller group keeps its ``lr`` and ``weight_decay``
    and is split into decay and no-decay subgroups by ``no_decay_*``, as the
    default groups are.
    ``muon_kwargs`` overrides the config key by key, for callers that build Muon
    without an ``OptimizerConfig`` at all.

    ``fused`` drives the stock ``AdamW`` path only: the state-offload optimizer
    selects the fused kernel from the backend (``FUSED_ADAMW_DEVICE_TYPES``) and
    takes the elementwise path elsewhere.
    """
    if optimizer_type == "muon":
        if optimizer_config is not None:
            muon_kwargs = {**_collect_muon_kwargs(optimizer_config), **(muon_kwargs or {})}
        if param_groups is not None:
            logger.warning_rank0(
                "build_optimizer(optimizer_type='muon') ignores the provided "
                "param_groups argument; all parameters are re-split by "
                "split_muon_adamw_params. To control vit vs. backbone learning "
                "rates with Muon, file a follow-up or use AdamW for now."
            )
        return _build_muon_with_adamw(
            model,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            fused=fused,
            no_decay_modules=no_decay_modules,
            no_decay_params=no_decay_params,
            muon_kwargs=muon_kwargs,
            optimizer_config=optimizer_config,
        )

    if param_groups is not None:
        param_groups = filter_empty_param_groups(param_groups)
        if not param_groups:
            raise ValueError("All optimizer param groups are empty; no trainable parameters to optimize.")

    if _should_build_extra_parallel_aware(model):
        return build_extra_parallel_fsdp2_optimizer(
            model,
            lr,
            betas,
            eps,
            weight_decay,
            fused,
            optimizer_type,
            param_groups,
            no_decay_modules,
            no_decay_params,
            optimizer_config=optimizer_config,
        )
    if param_groups is None:
        decay_param_names = get_parameter_names(model, no_decay_modules, no_decay_params)
        param_groups = [
            {
                "params": [p for n, p in model.named_parameters() if n in decay_param_names and p.requires_grad],
                "weight_decay": weight_decay,
            },
        ]
        no_decay_parameters, no_decay_parameter_names = [], []
        for n, p in model.named_parameters():
            if n not in decay_param_names and p.requires_grad:
                no_decay_parameter_names.append(n)
                no_decay_parameters.append(p)

        if len(no_decay_parameters) > 0:
            logger.info_rank0(f"Parameters without weight decay: {no_decay_parameter_names}")
            param_groups.append({"params": no_decay_parameters, "weight_decay": 0.0})
    else:
        # Split each caller group by no_decay_* as the ExtraParallel+FSDP2 path does,
        # keeping the group's lr, weight_decay and other custom settings.
        split_param_groups: List[Dict[str, Any]] = []
        for group_config in param_groups:
            group_weight_decay = group_config.get("weight_decay", weight_decay)
            group_subgroups = _make_param_groups_for_subset(
                model, group_config["params"], group_weight_decay, no_decay_modules, no_decay_params
            )
            for subgroup in group_subgroups:
                subgroup["lr"] = group_config.get("lr", lr)
                for key, value in group_config.items():
                    if key not in ["params", "lr", "weight_decay"]:
                        subgroup[key] = value
            split_param_groups.extend(group_subgroups)
        param_groups = split_param_groups

    # Filter again to cover the auto-built groups above: if the model has no
    # decayed params requiring grad, the decay group is empty and would carry
    # the same DCP-resume KeyError as an empty VLM vit group.
    param_groups = filter_empty_param_groups(param_groups)
    if not param_groups:
        raise ValueError("All optimizer param groups are empty; no trainable parameters to optimize.")

    if optimizer_config is not None and optimizer_config.state_offload == "cpu":
        # State offload is a placement choice, not a new algorithm: dispatch on it
        # first; the algorithm branch lives in the helper.
        return _build_state_offload_optimizer(
            optimizer_type,
            param_groups,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            optimizer_config=optimizer_config,
        )

    if optimizer_type == "adamw":
        foreach = not fused
        fused = fused
        optim = AdamW(param_groups, lr, betas, eps, weight_decay, fused=fused, foreach=foreach)
    elif optimizer_type == "adafactor":
        optim = _build_adafactor(param_groups, lr=lr, weight_decay=weight_decay, model=model)
    elif optimizer_type == "anyprecision_adamw":
        optim = AnyPrecisionAdamW(param_groups, lr, betas, eps, weight_decay)
    else:
        raise ValueError(
            "Only adamw, adafactor, anyprecision_adamw and muon are supported as optimizers; "
            f"got optimizer_type={optimizer_type!r}."
        )

    return optim


def _is_extra_parallel_param(p: torch.nn.Parameter, extra_parallel_names: Sequence[str]) -> Optional[str]:
    """Return the ExtraParallel name for a plan-sharded param, or ``None``.

    Under FSDP2 a plan shard is a DTensor on the ``{para}_fsdp`` mesh. Without the
    wrap (``extra_parallel_only``) it stays a plain local tensor, and only the
    ``spec_info`` the plan attached says it holds distinct rows on every rank.
    """
    if DTensor is None or not isinstance(p, DTensor):
        spec_info = getattr(p, "spec_info", None)
        if spec_info is not None and isinstance(spec_info.placement, Shard):
            if spec_info.para_name in extra_parallel_names:
                return spec_info.para_name
        return None
    mesh = getattr(p, "device_mesh", None)
    names = getattr(mesh, "mesh_dim_names", []) if mesh is not None else []
    for para in extra_parallel_names:
        if f"{para}_fsdp" in names:
            return para
    return None


def _muon_param_groups(
    params: List[torch.nn.Parameter],
    head_blocks_by_param: Dict[int, int],
) -> Union[List[torch.nn.Parameter], List[Dict[str, Any]]]:
    """Split ``params`` into one Muon param group per head-block count.

    Groups are emitted in ascending block order so every rank iterates them in
    the same order: the all-to-all pairing in ``DistributedMuon`` is
    position-based.
    """
    if not head_blocks_by_param:
        return list(params)

    by_blocks: Dict[int, List[torch.nn.Parameter]] = {}
    for p in params:
        by_blocks.setdefault(head_blocks_by_param.get(id(p), 1), []).append(p)
    # The unsplit group stays free of ``head_blocks`` so its DCP state dict keys
    # match a run with head splitting disabled.
    return [
        {"params": group_params} if blocks == 1 else {"params": group_params, "head_blocks": blocks}
        for blocks, group_params in sorted(by_blocks.items())
    ]


def _build_muon_with_adamw(
    model: "nn.Module",
    lr: float,
    betas: Tuple[float, float],
    eps: float,
    weight_decay: float,
    fused: bool,
    no_decay_modules: Optional[List[str]],
    no_decay_params: Optional[List[str]],
    muon_kwargs: Optional[Dict[str, Any]],
    optimizer_config: Optional["OptimizerConfig"] = None,
) -> "MultiOptimizer":
    """Build a Muon (2D/3D hidden weights) + AdamW (everything else) MultiOptimizer.

    ExtraParallel params are split into separate sub-optimizers so DCP state
    dict keys and grad-clipping metadata stay keyed by mesh.
    """
    muon_kwargs = dict(muon_kwargs or {})
    # Placement for Muon's momentum buffer. The AdamW half of this multi-optimizer
    # has its own state-offload branch below; Muon needs its own because its
    # momentum is one tensor per parameter, not two, and is read every step.
    state_offload = optimizer_config is not None and optimizer_config.state_offload == "cpu"
    state_offload_pin_memory = True if optimizer_config is None else optimizer_config.state_offload_pin_memory
    state_offload_fraction = 0.8 if optimizer_config is None else optimizer_config.state_offload_device_memory_fraction
    # Summary-only keys; not DistributedMuon ctor args.
    expert_zero_comm = bool(muon_kwargs.pop("expert_zero_comm", False))
    adamw_lr = float(lr)
    head_group_size = int(muon_kwargs.pop("head_group_size", 0) or 0)
    head_split_modules = tuple(muon_kwargs.pop("head_split_modules", None) or ())
    if head_group_size < 0:
        raise ValueError(f"muon_head_group_size must be >= 0 (0 disables head splitting), got {head_group_size}")
    if head_group_size >= 1 and not head_split_modules:
        raise ValueError(
            f"muon_head_group_size={head_group_size} requires muon_head_split_modules: there is no "
            "default list, because which attention projections benefit from head splitting depends "
            "on the architecture. List the modules to split as leaf names or dotted path suffixes, "
            "e.g. ['self_attn.q_b_proj'] for DeepSeek V4/V3 MLA up-projections or "
            "['q_proj', 'k_proj', 'v_proj'] for GQA attention."
        )
    # The single owner of the Muon-vs-AdamW LR policy: an unset Muon LR either
    # inherits the AdamW LR (match_rms_adamw) or takes the Moonlight-style 25x.
    muon_lr_explicit = muon_kwargs.get("lr") is not None
    if not muon_lr_explicit:
        adjust_lr_fn = muon_kwargs.get("adjust_lr_fn", "match_rms_adamw")
        muon_kwargs["lr"] = adamw_lr if adjust_lr_fn == "match_rms_adamw" else 25.0 * adamw_lr
    muon_params, adamw_params, muon_names, adamw_names = split_muon_adamw_params(
        model,
        no_decay_modules=no_decay_modules,
        no_decay_params=no_decay_params,
    )
    if not muon_params:
        raise ValueError(
            "Muon optimizer was selected but the model has no eligible 2D/3D parameters. "
            "Falling back to AdamW would be silent so we raise instead."
        )

    head_blocks_by_param: Dict[int, int] = {}
    head_split_names: List[str] = []
    if head_group_size >= 1:
        blocks_by_fqn = infer_head_block_counts(model, head_group_size, head_split_modules)
        muon_name_set = set(muon_names)
        param_by_name = dict(model.named_parameters())
        for fqn, blocks in sorted(blocks_by_fqn.items()):
            if fqn not in muon_name_set:  # routed to AdamW, nothing to scope
                continue
            head_blocks_by_param[id(param_by_name[fqn])] = blocks
            head_split_names.append(fqn)
        if not head_split_names:
            logger.warning_rank0(
                f"[Muon] muon_head_group_size={head_group_size} matched no attention projection; "
                f"every param stays on full-matrix Muon. Check muon_head_split_modules="
                f"{list(head_split_modules)} against this architecture's attention module names."
            )

    extra_parallel_aware = _should_build_extra_parallel_aware(model)
    parallel_state = get_parallel_state() if extra_parallel_aware else None
    extra_parallel_names = list(parallel_state.extra_parallel_names) if extra_parallel_aware else []

    def _split_by_ep(
        params: List[torch.nn.Parameter],
    ) -> Tuple[Dict[str, List[torch.nn.Parameter]], List[torch.nn.Parameter]]:
        per_para: Dict[str, List[torch.nn.Parameter]] = {p: [] for p in extra_parallel_names}
        non_para: List[torch.nn.Parameter] = []
        if not extra_parallel_aware:
            return per_para, list(params)
        for p in params:
            para = _is_extra_parallel_param(p, extra_parallel_names)
            if para is not None:
                per_para[para].append(p)
            else:
                non_para.append(p)
        return per_para, non_para

    muon_per_para, muon_non_para = _split_by_ep(muon_params)
    adamw_per_para, adamw_non_para = _split_by_ep(adamw_params)

    muon_lr = float(muon_kwargs.get("lr", 2e-2))
    adjust_lr_fn = muon_kwargs.get("adjust_lr_fn", "match_rms_adamw")
    ns_implementation = muon_kwargs.get("ns_implementation", "gram_quack")
    ns_steps = int(muon_kwargs.get("ns_steps", 5))
    lr_source = (
        "explicit"
        if muon_lr_explicit
        else (
            "inherit optimizer.lr (match_rms_adamw)"
            if adjust_lr_fn == "match_rms_adamw"
            else "25x optimizer.lr (original)"
        )
    )
    logger.info_rank0(
        f"Muon optimizer: {len(muon_params)} param(s) on Muon, {len(adamw_params)} on AdamW. "
        f"First few Muon params: {muon_names[:5]}; first few AdamW params: {adamw_names[:5]}."
    )
    logger.info_rank0(
        "[Muon] "
        f"ns_implementation={ns_implementation}, ns_steps={ns_steps}, "
        f"adjust_lr_fn={adjust_lr_fn}, "
        f"muon_lr={muon_lr:g} ({lr_source}), adamw_lr={adamw_lr:g}, "
        f"muon_weight_decay={float(muon_kwargs.get('weight_decay', 0.0)):g}, "
        f"adamw_weight_decay={float(weight_decay):g}, "
        f"momentum={float(muon_kwargs.get('momentum', 0.95)):g}, "
        f"nesterov={bool(muon_kwargs.get('nesterov', True))}, "
        f"expert_zero_comm={expert_zero_comm} "
        "(applied at FSDP parallelize; see [muon_expert_zero_comm] logs), "
        f"expert_ns_max_experts={int(muon_kwargs.get('expert_ns_max_experts', -1))} "
        "(-1 = NS chunking disabled)."
    )
    if head_split_names:
        blocks_hist: Dict[int, int] = {}
        for blocks in head_blocks_by_param.values():
            blocks_hist[blocks] = blocks_hist.get(blocks, 0) + 1
        logger.info_rank0(
            f"[Muon] head split: {len(head_split_names)} param(s) orthogonalized in blocks of "
            f"{head_group_size} head(s); {{blocks: params}}={dict(sorted(blocks_hist.items()))}; "
            f"first few: {head_split_names[:3]}."
        )
    if extra_parallel_aware:
        for para in extra_parallel_names:
            logger.info_rank0(
                f"Muon split for {para}: muon_{para}={len(muon_per_para[para])}, "
                f"adamw_{para}={len(adamw_per_para[para])}, "
                f"muon_non_extra_parallel={len(muon_non_para)}, adamw_non_extra_parallel={len(adamw_non_para)}"
            )

    def _make_muon(params: List[torch.nn.Parameter]) -> DistributedMuon:
        return DistributedMuon(
            _muon_param_groups(params, head_blocks_by_param),
            lr=muon_kwargs.get("lr", 2e-2),
            weight_decay=muon_kwargs.get("weight_decay", 0.0),
            momentum=muon_kwargs.get("momentum", 0.95),
            nesterov=muon_kwargs.get("nesterov", True),
            ns_coefficients=tuple(muon_kwargs.get("ns_coefficients", (3.4445, -4.7750, 2.0315))),
            eps=muon_kwargs.get("eps", 1e-7),
            ns_steps=muon_kwargs.get("ns_steps", 5),
            adjust_lr_fn=muon_kwargs.get("adjust_lr_fn", "match_rms_adamw"),
            ns_implementation=muon_kwargs.get("ns_implementation", "gram_quack"),
            gram_ns_reset_iterations=muon_kwargs.get("gram_ns_reset_iterations", (2,)),
            expert_ns_max_experts=muon_kwargs.get("expert_ns_max_experts", -1),
            state_offload=state_offload,
            state_offload_pin_memory=state_offload_pin_memory,
            state_offload_device_memory_fraction=state_offload_fraction,
        )

    def _make_adamw(params: List[torch.nn.Parameter]) -> Optimizer:
        groups = _make_param_groups_for_subset(model, params, weight_decay, no_decay_modules, no_decay_params)
        if state_offload:
            # Same placement choice as the Muon half: the AdamW leaf (embeddings,
            # lm_head, norms) keeps its two moments on the host too.
            from .swap_adamw import SwapAdamW

            return SwapAdamW(
                groups,
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                device_memory_fraction=(
                    0.8 if optimizer_config is None else optimizer_config.state_offload_device_memory_fraction
                ),
                pin_memory=state_offload_pin_memory,
            )
        foreach = not fused
        return AdamW(groups, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, fused=fused, foreach=foreach)

    optimizer_dict: Dict[str, Optimizer] = {}
    if extra_parallel_aware:
        for para in extra_parallel_names:
            if muon_per_para[para]:
                optimizer_dict[f"muon_{para}"] = _make_muon(muon_per_para[para])
        if muon_non_para:
            optimizer_dict["muon_non_extra_parallel"] = _make_muon(muon_non_para)
    else:
        optimizer_dict["muon"] = _make_muon(muon_non_para)

    if extra_parallel_aware:
        for para in extra_parallel_names:
            if adamw_per_para[para]:
                optimizer_dict[para] = _make_adamw(adamw_per_para[para])
        if adamw_non_para:
            optimizer_dict["non_extra_parallel"] = _make_adamw(adamw_non_para)
    elif adamw_params:
        optimizer_dict["adamw"] = _make_adamw(adamw_non_para)

    # Say where the state actually landed. A run configured for host momentum
    # looks identical in the logs whether the offload took or silently did nothing.
    if state_offload:
        for name, sub in optimizer_dict.items():
            if not hasattr(sub, "state_offload"):
                continue
            resident = sum(
                local.numel() * local.element_size()
                for group in sub.param_groups
                for p in group["params"]
                for local in (p.to_local() if hasattr(p, "to_local") else p,)
            )
            logger.info_rank0(
                f"[state_offload] {name}: {type(sub).__name__} keeps momentum on host "
                f"({resident / 1024**3:.2f} GiB of local shard momentum, streamed in budget-sized batches)"
            )

    # Grad clipping groups by mesh, not by optimizer type.
    if extra_parallel_aware:
        model._extra_parallel_param_groups = {
            para: list(muon_per_para[para]) + list(adamw_per_para[para]) for para in extra_parallel_names
        }
        model._extra_parallel_param_groups["non_extra_parallel"] = list(muon_non_para) + list(adamw_non_para)

    return MultiOptimizer(model, optimizer_dict, key_names=list(optimizer_dict.keys()))


def build_extra_parallel_fsdp2_optimizer(
    model: "nn.Module",
    lr: float = 1e-3,
    betas: Tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    weight_decay: float = 1e-2,
    fused: bool = False,
    optimizer_type: str = "adamw",
    param_groups: Optional[List[Dict[str, Any]]] = None,
    no_decay_modules: Optional[List[str]] = None,
    no_decay_params: Optional[List[str]] = None,
    optimizer_config: Optional["OptimizerConfig"] = None,
):
    """
    Build a MultiOptimizer instance when model is parallelized with ExtraParallel+FSDP2

    If param_groups provided, it can be a list of dicts with arbitrary parameter groups:
    - Example: [{"params": params1, "lr": lr1},
                {"params": params2, "lr": lr2},
                {"params": params3, "lr": lr3}]
    - Each group's params are automatically split into ExtraParallel1, ExtraParallel2, ... and non-ExtraParallel based on DTensor mesh
    - Custom learning rates and other optimizer settings are preserved per group
    """
    parallel_state = get_parallel_state()

    # Collect all ExtraParallel and non-ExtraParallel parameters across all groups
    extra_parallel_groups = {
        para: []  # List[Dict[str, Any]]
        for para in parallel_state.extra_parallel_names
    }
    non_extra_parallel_groups: List[Dict[str, Any]] = []

    # Process custom param_groups if provided
    if param_groups is not None:
        # Validate param_groups structure
        assert isinstance(param_groups, list), "param_groups must be a list"

        # Process each parameter group
        for group_config in param_groups:
            assert "params" in group_config, (
                f"Each group in param_groups must contain 'params' key, got: {group_config}"
            )

            # Extract group-specific settings
            group_lr = group_config.get("lr", lr)
            group_weight_decay = group_config.get("weight_decay", weight_decay)
            group_params = group_config["params"]

            # Split this group's params into ExtraParallel and non-ExtraParallel
            group_extra_parallel_params = {
                para: []  # List[torch.nn.Parameter]
                for para in parallel_state.extra_parallel_names
            }
            group_non_extra_parallel_params: List[torch.nn.Parameter] = []

            for p in group_params:
                if not p.requires_grad:
                    continue

                para = _is_extra_parallel_param(p, parallel_state.extra_parallel_names)
                if para is not None:
                    group_extra_parallel_params[para].append(p)
                else:
                    group_non_extra_parallel_params.append(p)

            # Create subgroups with weight decay handling
            for para in parallel_state.extra_parallel_names:
                if group_extra_parallel_params[para]:
                    group_para_subgroups = _make_param_groups_for_subset(
                        model, group_extra_parallel_params[para], group_weight_decay, no_decay_modules, no_decay_params
                    )
                    for subgroup in group_para_subgroups:
                        subgroup["lr"] = group_lr
                        # Preserve other custom settings from original group
                        for key, value in group_config.items():
                            if key not in ["params", "lr", "weight_decay"]:
                                subgroup[key] = value
                    extra_parallel_groups[para].extend(group_para_subgroups)

            if group_non_extra_parallel_params:
                group_non_extra_parallel_subgroups = _make_param_groups_for_subset(
                    model, group_non_extra_parallel_params, group_weight_decay, no_decay_modules, no_decay_params
                )
                for subgroup in group_non_extra_parallel_subgroups:
                    subgroup["lr"] = group_lr
                    # Preserve other custom settings from original group
                    for key, value in group_config.items():
                        if key not in ["params", "lr", "weight_decay"]:
                            subgroup[key] = value
                non_extra_parallel_groups.extend(group_non_extra_parallel_subgroups)
    else:
        # Default case (param_groups is None): all model parameters with uniform settings(lr)
        extra_parallel_params = {
            para: []  # List[torch.nn.Parameter]
            for para in parallel_state.extra_parallel_names
        }
        non_extra_parallel_params: List[torch.nn.Parameter] = []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue

            para = _is_extra_parallel_param(p, parallel_state.extra_parallel_names)
            if para is not None:
                logger.debug_rank0(f"Adding {name} to {para}_params in extra_parallel+fsdp2 optimizer")
                extra_parallel_params[para].append(p)
            else:
                logger.debug_rank0(f"Adding {name} to non_extra_parallel_params in extra_parallel+fsdp2 optimizer")
                non_extra_parallel_params.append(p)

        # Build param groups with weight decay handling
        extra_parallel_groups = {
            para: _make_param_groups_for_subset(
                model, extra_parallel_params[para], weight_decay, no_decay_modules, no_decay_params
            )
            for para in parallel_state.extra_parallel_names
        }
        non_extra_parallel_groups = _make_param_groups_for_subset(
            model, non_extra_parallel_params, weight_decay, no_decay_modules, no_decay_params
        )

    # Each SwapAdamW leaf owns its own swap stream: the MultiOptimizer steps its
    # leaves serially and every leaf drains its stream at the end of its own
    # ``step``, so there is no cross-leaf copy to serialize.

    def _build(groups: Sequence[Dict[str, Any]]) -> Optimizer:
        if optimizer_config is not None and optimizer_config.state_offload == "cpu":
            # Same outer dispatch as the dense path: offload decides placement,
            # the helper decides the algorithm.
            return _build_state_offload_optimizer(
                optimizer_type,
                groups,
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                optimizer_config=optimizer_config,
            )
        if optimizer_type == "adamw":
            nonlocal fused
            foreach = not fused
            _fused = fused
            return AdamW(groups, lr, betas, eps, weight_decay, fused=_fused, foreach=foreach)
        elif optimizer_type == "adafactor":
            return _build_adafactor(groups, lr=lr, weight_decay=weight_decay, model=model)
        elif optimizer_type == "anyprecision_adamw":
            return AnyPrecisionAdamW(groups, lr, betas, eps, weight_decay)
        else:
            raise ValueError("Only adamw, adafactor and anyprecision_adamw are supported as optimizers.")

    optimizer_dict: Dict[str, Optimizer] = {}
    for para in parallel_state.extra_parallel_names:
        if extra_parallel_groups[para]:
            optimizer_dict[para] = _build(extra_parallel_groups[para])
    if non_extra_parallel_groups:
        optimizer_dict["non_extra_parallel"] = _build(non_extra_parallel_groups)

    # cache for ExtraParallel-aware grad clipping helpers
    model._extra_parallel_param_groups = {
        para: [p for g in extra_parallel_groups[para] for p in g.get("params", [])]
        if extra_parallel_groups[para]
        else []
        for para in parallel_state.extra_parallel_names
    }
    model._extra_parallel_param_groups["non_extra_parallel"] = (
        [p for g in non_extra_parallel_groups for p in g.get("params", [])] if non_extra_parallel_groups else []
    )
    # Sidecar set for the grad clipper: ids of ``LoraSharedExperts`` LoRA params
    # that landed in some ``extra_parallel_params[para]`` bucket above. They live
    # on the inner ``ep_fsdp`` FSDP mesh (so they cannot be moved to the
    # ``non_extra_parallel`` optimizer — its DTensors are on a different mesh and
    # ``foreach_*`` ops reject mixed-mesh tensor lists), but unlike the EP-sliced
    # base experts and Mode-1 per-expert LoRA they are *replicated* across the
    # EP group (kept in lock-step by ``LoraSharedExperts._ensure_ep_grad_sync_hooks``).
    # ``extra_parallel_fsdp2_clip_grad_norm`` uses this set to skip the EP all-reduce
    # for these params; otherwise their squared norms are summed once per EP rank
    # and the global norm comes out larger than the EP=1 baseline, breaking
    # cross-EP grad-norm parity (and therefore any optimizer step that depends
    # on the clipped grad).
    model._ep_replicated_lora_param_ids = _collect_ep_replicated_lora_param_ids(model)

    key_names = list(optimizer_dict.keys())

    # Build MultiOptimizer and attach a pre-step hook to sanitize DTensor states
    multi_opt = MultiOptimizer(model, optimizer_dict, key_names=key_names)

    return multi_opt
