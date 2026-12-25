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

"""VeOmni node executors for SeedOmni graphs.

The graphs only *select* which node runs next; these functions are the
**VeOmni executor** — they unwrap FSDP/DDP wrappers, scope each module's
:class:`ParallelState`, optionally profile the node, and run the training
pre/forward/post chain (including metric metering) or the eager generation
endpoint.
"""

from contextlib import nullcontext
from typing import Any, Callable, ContextManager, Dict, Optional

from ..graphs.base import NodeDef
from ..mixins.training_module_mixin import run_post_forward, run_pre_forward
from ..modeling_omni import LOSS_KEY
from .dispatch import call_graph_endpoint, unwrap_graph_module
from .graph_profiler import GraphProfiler


def execute_train_node(
    wrapped: Any,
    node: NodeDef,
    batch: Dict[str, Any],
    *,
    profiler: Optional[GraphProfiler] = None,
    scope_fn: Optional[Callable[[str], ContextManager]] = None,
    hook_prefix: str = "carrier",
) -> Dict[str, Any]:
    """Run one training node under VeOmni (unwrap + scope + profile + meter).

    ``wrapped`` is ``node.module``'s execution module (its DDP/LoRA/FSDP2
    wrapper when there is one, otherwise the bare :class:`PretrainedOmniModule`).
    Scopes its :class:`ParallelState` (via ``scope_fn`` — vocab-parallel ``emb``
    / MoE EP groups), and runs the paired ``hook_prefix`` pre/post hooks
    (``"carrier"`` by default, ``"packed"`` for flat mask-based packed batches,
    or any custom prefix registered via ``@pre_forward(..., prefix=...)``),
    dispatching through the **wrapped** module so DDP/FSDP hooks fire
    (non-``forward`` methods via the ``call_graph_endpoint`` trampoline).
    ``raw`` (the graph hook owner) owns the hook methods; FSDP2 is in-place
    (``raw is wrapped``) while DDP wraps (``raw = wrapped.module``).

    Returns the (mutated) ``batch``.
    """
    method = node.method
    raw = unwrap_graph_module(wrapped, module_name=node.module)

    module_context = scope_fn(node.module) if scope_fn is not None else nullcontext()
    profile_context = profiler.node(f"forward:{node.name}") if profiler is not None else nullcontext()

    inputs = batch

    with module_context, profile_context:
        inputs = run_pre_forward(raw, hook_prefix, method, inputs)

        if hasattr(raw, "metric_meter_add"):
            raw.metric_meter_add(method)

        outputs = call_graph_endpoint(wrapped, raw, method=method, kwargs=inputs)

        outputs = run_post_forward(raw, hook_prefix, method, outputs)

    batch.update(outputs)
    return batch


class TrainNodeRunner:
    """The ``node_runner`` VeOmni injects into :meth:`OmniModel.forward`.

    :meth:`OmniModel.forward` owns the graph walk and knows nothing about this
    package; everything VeOmni-specific about running a node — wrapper unwrap,
    ``ParallelState`` scoping, metering, graph profiling — lives here. State is
    per-forward (``_prev_node`` only exists to label node transitions), so the
    runtime builds one per step rather than reusing it.
    """

    def __init__(
        self,
        *,
        profiler: Optional[GraphProfiler] = None,
        scope_fn: Optional[Callable[[str], ContextManager]] = None,
        hook_prefix: str = "carrier",
    ) -> None:
        self.profiler = profiler
        self.scope_fn = scope_fn
        self.hook_prefix = hook_prefix
        self._prev_node: Optional[NodeDef] = None

    def __call__(self, wrapped: Any, node: NodeDef, batch: Dict[str, Any]) -> None:
        profiler = self.profiler
        if profiler is not None and self._prev_node is not None:
            profiler.record(f"transition: -> {node.name}")

        execute_train_node(
            wrapped,
            node,
            batch,
            profiler=profiler,
            scope_fn=self.scope_fn,
            hook_prefix=self.hook_prefix,
        )

        # ``OmniModel.forward`` pops the loss right after this returns, so the
        # per-node loss marker has to be recorded while the key is still here.
        if profiler is not None and LOSS_KEY in batch:
            profiler.record(f"loss:{node.name}")
        self._prev_node = node


def execute_generation_node(
    modules: Dict[str, Any],
    node: NodeDef,
    ctx: Dict[str, Any],
    *,
    state_name: str,
    generation_kwargs: Optional[Dict[str, Any]] = None,
    profiler: Optional[GraphProfiler] = None,
    scope_fn: Optional[Callable[[str], ContextManager]] = None,
) -> Dict[str, Any]:
    """Run one generation node under VeOmni (unwrap + scope + profile).

    Same hooks as :meth:`OmniModel._run_generation_node` — optional
    ``pre_generate`` → endpoint (with ``generation_kwargs``) → optional
    ``post_generate`` — so eager and distributed inference run one module the
    same way. No metric meter. ``state_name`` only labels the profiler node.

    Returns the (mutated) ``ctx``.
    """
    method = node.method
    wrapped = modules.get(node.module)
    if wrapped is None:
        raise KeyError(
            f"execute_generation_node: module '{node.module}' (node '{node.name}') missing "
            f"from modules dict. Provided: {sorted(modules)}."
        )
    raw = unwrap_graph_module(wrapped, module_name=node.module)

    module_context = scope_fn(node.module) if scope_fn is not None else nullcontext()
    profile_context = (
        profiler.node(f"[State|{state_name}] {node.name}: {node.module}.{method}")
        if profiler is not None
        else nullcontext()
    )
    pre_generate = getattr(raw, "pre_generate", None)
    post_generate = getattr(raw, "post_generate", None)
    with module_context, profile_context:
        inputs = pre_generate(method=method, **ctx) if pre_generate is not None else ctx
        outputs = call_graph_endpoint(
            wrapped,
            raw,
            method=method,
            kwargs={**inputs, "generation_kwargs": generation_kwargs},
        )
        if not isinstance(outputs, dict):
            raise TypeError(f"FSM node '{node.name}'.{method} must return a dict; got {type(outputs).__name__}.")
        if post_generate is not None:
            outputs = post_generate(method=method, **outputs)
    ctx.update(outputs)
    return ctx


__all__ = ["TrainNodeRunner", "execute_generation_node", "execute_train_node"]
