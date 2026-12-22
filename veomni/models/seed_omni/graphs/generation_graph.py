"""
GenerationGraph: FSM view over inline edge lists for inference.

The FSM drives multi-modal generation by cycling through *named states*.
Each state specifies:

  body
      An ordered list of inline **edges** (``{from, to}`` dicts whose endpoints
      are ``module[.method]`` strings; a bare module defaults to ``.generate``).
      Per FSM step the body is walked in **topological order**:

      1. Pre-compute, per node ``X`` appearing in body, the count of
         body edges with ``to: X`` (its in-body fan-in).
      2. Walk the body edges in declaration order.  For each edge ``e``:

         a. Ensure ``e.from_`` is executed.  If it has any unprocessed
            in-body fan-in, that's a body-ordering bug — error.
         b. Decrement ``e.to``'s pending fan-in.  ``pending`` is a gate on
            a later ``from_`` appearance of that node, not a trigger to
            run ``e.to``.  A node that only appears as ``to:`` is never
            executed; pin a leaf with ``{from: leaf, to: end}``.

      Each executed node merges its return dict into ``ctx`` directly
      (``ctx.update(out)``).  Edges declare execution order only — they
      do not route individual fields.  Modules write whatever keys the next
      node needs onto ``ctx`` (``input_ids``, ``hidden_states``, …).

      This rule generalises "first-encounter execution":

        * For purely linear bodies (e.g. ``s1`` =
          ``module_A → module_B → module_C``) it executes every node exactly
          once, in declaration order.
        * For multi-source nodes (``module_B`` consumes keys written by both
          ``module_A`` and ``module_C``) the backbone executes only after the
          last in-body fan-in edge has fired — both keys are already
          in ``ctx`` from upstream ``ctx.update(out)`` calls.
        * For self-feedback bodies (``s2`` =
          ``module_B → module_A, module_A → module_B``) ``module_A`` writes
          a key into ``ctx``; the next ``module_B`` step reads it directly —
          no edge renaming.

      An edge with ``to: end`` is purely declarative — it pins the producing
      node into the active set without routing anywhere.

Default method
--------------
A bare endpoint (``module`` with no ``.method``) defaults to ``generate`` in the
FSM view.  A dotted endpoint (``module.method`` — e.g. ``encode``, ``decode``,
``emit_image_start``) is taken verbatim on the yielded :class:`NodeDef`.

  transitions
      Ordered list of ``{condition: ..., next_state: S}`` items checked after
      every iteration of the state body.  First matching condition wins.

      A state has **no iteration-count budget**: its body runs once and then
      keeps iterating until one of its transitions fires.  Modules — not the
      FSM — decide when a state ends, either by raising a signal (the AR
      loop case) or implicitly after a single pass (the bridge/leaf case,
      via a ``default`` transition).  Supported conditions:

        ``{type: module_signal, key: K}``
            Fires when ``context["module_signal"] == K``.  Modules write a
            one-shot string signal into ``ctx["module_signal"]`` from inside
            ``generate_step`` / ``decode`` (e.g. ``module_A.decode`` sets
            ``"advance"`` / ``"done"``).  The framework **auto-clears**
            ``ctx["module_signal"]`` once the transition fires.  This is how
            an AR loop state keeps iterating until its module says "done".
            The FSM never inspects raw token ids — vocabulary semantics stay
            inside the module.

        ``{type: default}``
            The catch-all (switch-``default``) branch — matches
            unconditionally.  Because transitions are evaluated in order and
            the first match wins, a ``default`` is the lowest-priority
            **fallback**: it fires only when none of the conditions listed
            *before* it matched.  It MUST therefore be the last transition in
            a state (the FSM rejects a ``default`` that isn't, since any
            transition after it would be dead code).  Two uses:

            * sole transition on a deterministic single-pass bridge / leaf
              state (prompt encode, ``<boi>`` / ``<eoi>`` emit) — run the
              body once, then advance;
            * the else-branch after one or more ``module_signal`` checks
              (e.g. "sampled a normal text token → keep decoding").

Usage
-----
  >>> fsm = GenerationGraph(config.generation_graph)
  >>> fsm.reset()
  >>> ctx = {"input_ids": ..., "attention_mask": ...}
  >>> while not fsm.is_done():
  ...     for node in fsm.iter_nodes(ctx):          # graph selects; caller runs
  ...         run_node(modules, node, ctx)
  ...     fsm.maybe_transition(ctx)

See also
--------
``base.py``           — NodeDef / EdgeDef / END shared types.
``training_graph.py``  — DAG view driven by ``OmniConfig.training_graph``.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional

from .base import (
    EdgeDef,
    NodeDef,
    is_end,
    validate_graph_modules,
)


# Default method for a bare endpoint in the inference FSM (training uses
# ``forward``).  Dotted endpoints (``module.method``) override this.
_FSM_DEFAULT_METHOD: str = "generate"


def _mermaid_id(name: str) -> str:
    """Sanitise a canonical ``module.method`` node name into a Mermaid-safe id."""
    return name.replace(".", "_").replace("-", "_")


# Reserved name for the framework-injected terminal state.  Every FSM
# automatically gains a ``done`` state with empty body and no transitions —
# users must NOT declare it in their YAML.  Transitions whose ``next_state``
# is ``"done"`` land here. Entering ``done`` means the previous state's body
# already ran to completion (EOS / a finished image span); artefacts were
# collected from ``ctx["generated"]`` on that step. ``finalize`` is **not**
# invoked on this path — only when the driver aborts before ``done``
# (``max_new_tokens``).
DONE_STATE_NAME: str = "done"

# Reserved name for the framework-injected tick-pause state used by full-duplex
# Tick-Driven inference graphs (e.g., 480 ms TDM slices). Entering ``tick_yield``
# pauses the FSM cleanly at the end of a tick while keeping every module's live
# KV-cache intact until :meth:`GenerationGraph.resume_tick` re-enters
# ``tick_entry`` on the next tick.
TICK_YIELD_STATE_NAME: str = "tick_yield"

# Single ctx slot for module-driven FSM transitions.  Modules set
# ``ctx[FSM_SIGNAL_KEY] = "<signal_name>"``; YAML ``module_signal.key``
# matches that string value (not a separate boolean flag per signal).
FSM_SIGNAL_KEY: str = "module_signal"


_KNOWN_CONDITION_TYPES = frozenset({"module_signal", "default"})


@dataclass
class _Condition:
    type: str
    key: Optional[str] = None  # required by `module_signal`, forbidden otherwise

    def __post_init__(self) -> None:
        # Catch malformed YAML at FSM build time, not at first transition
        # check (which would otherwise silently never fire).
        if self.type not in _KNOWN_CONDITION_TYPES:
            raise ValueError(f"Unknown FSM condition type '{self.type}'. Supported: {sorted(_KNOWN_CONDITION_TYPES)}.")
        if self.type == "module_signal" and not self.key:
            raise ValueError("Condition `module_signal` requires a non-empty `key`.")
        if self.type != "module_signal" and self.key is not None:
            raise ValueError(f"Condition `{self.type}` does not accept `key`.")

    def check(self, context: Dict[str, Any]) -> bool:
        if self.type == "module_signal":
            return context.get(FSM_SIGNAL_KEY) == self.key
        if self.type == "default":
            return True
        return False

    def describe(self) -> str:
        if self.type == "module_signal":
            return f"module_signal({self.key})"
        return self.type


@dataclass
class _Transition:
    condition: _Condition
    next_state: str


@dataclass
class FiredTransition:
    """A transition that just fired in :meth:`GenerationGraph.maybe_transition`.

    Returned to the caller so it can format a transition trace if desired.
    """

    from_state: str
    to_state: str
    condition: str  # human-readable condition description, e.g. ``module_signal(text_done)``


class _State:
    """Parsed FSM state.

    ``body`` is a list of inline :class:`EdgeDef` parsed from ``{from, to}``
    dicts (endpoints are ``module[.method]`` strings, bare → ``.generate``).
    The *node sequence* — the unique nodes appearing as ``from``/``to``
    endpoints in declaration order, excluding ``end`` — is precomputed for
    stable iteration.
    """

    def __init__(
        self,
        name: str,
        spec: Dict,
    ):
        self.name = name
        body_specs: List[Any] = list(spec.get("body", []))

        body: List[EdgeDef] = []
        for item in body_specs:
            if not isinstance(item, dict):
                raise ValueError(
                    f"State '{name}' body items must be inline `{{from, to}}` edge dicts "
                    f"(endpoints as `module[.method]` strings). Got: {item!r}"
                )
            body.append(EdgeDef.parse(item, default_method=_FSM_DEFAULT_METHOD))
        self.body: List[EdgeDef] = body

        # Derive node sequence: unique nodes by first appearance, skipping `end`.
        seen: set = set()
        sequence: List[str] = []
        for e in body:
            for node in (e.from_node, e.to_node):
                if node is None or node.name in seen:
                    continue
                seen.add(node.name)
                sequence.append(node.name)
        self.node_sequence: List[str] = sequence

        self.transitions: List[_Transition] = [
            _Transition(
                condition=_Condition(**t["condition"]),
                next_state=t["next_state"],
            )
            for t in spec.get("transitions", [])
        ]

        # A `default` condition matches unconditionally, so with first-match
        # ordering it is the lowest-priority fallback — anything after it is
        # dead code.  Reject that at build time so the priority is explicit.
        for i, trans in enumerate(self.transitions[:-1]):
            if trans.condition.type == "default":
                raise ValueError(
                    f"State '{name}': a `default` transition must be last (it fires "
                    f"unconditionally, so the {len(self.transitions) - i - 1} transition(s) after "
                    f"it would never run). Move `default` to the end of `{name}.transitions`."
                )


class GenerationGraph:
    """FSM view over the nodes / edges pools that drives multi-modal inference.

    Parameters
    ----------
    fsm_config:
        The ``generation_graph`` section of ``OmniConfig``.  Must have:
        ``initial`` (str) and ``states`` (dict of state specs).  Each state's
        ``body`` is a list of inline ``{from, to}`` edge dicts; the node pool
        is derived from their endpoints.

    Construction checks only the FSM's own structure. The endpoints are checked
    against the loaded modules by :meth:`validate_modules` before a request
    runs: a training job builds this graph too, but may load only a subset of
    the modules it names (an ``offline_embedding`` run loads just the encoder).
    """

    def __init__(self, generation_graph: Dict):
        # `done` is reserved — auto-injected below.  Users must NOT redeclare
        # it; doing so silently lets a custom body/transitions override the
        # framework's terminal semantics, which is exactly the kind of magic
        # we are trying to avoid.
        for reserved in (DONE_STATE_NAME, TICK_YIELD_STATE_NAME):
            if reserved in generation_graph["states"]:
                raise ValueError(
                    f"State name '{reserved}' is reserved and auto-injected by the framework. "
                    f"Do not declare a `{reserved}:` block; transitions with "
                    f"`next_state: {reserved}` land on the built-in sentinel state."
                )

        self._initial: str = generation_graph["initial"]
        self._tick_entry: str = generation_graph.get("tick_entry", self._initial)
        self._states: Dict[str, _State] = {
            name: _State(name, spec) for name, spec in generation_graph["states"].items()
        }

        # Inject the built-in terminal and tick-yield pause states. Empty body,
        # no outgoing transitions: the FSM rests here.
        self._states[DONE_STATE_NAME] = _State(DONE_STATE_NAME, {"body": [], "transitions": []})
        self._states[TICK_YIELD_STATE_NAME] = _State(TICK_YIELD_STATE_NAME, {"body": [], "transitions": []})

        # Derive the node pool from every state's body edges (canonical names).
        self._node_pool: Dict[str, NodeDef] = {}
        for state in self._states.values():
            for edge in state.body:
                for node in (edge.from_node, edge.to_node):
                    if node is not None and node.name not in self._node_pool:
                        self._node_pool[node.name] = node

        if self._initial not in self._states:
            raise KeyError(
                f"GenerationGraph initial state '{self._initial}' not in declared states {sorted(self._states)}."
            )
        if self._tick_entry not in self._states or self._tick_entry in (DONE_STATE_NAME, TICK_YIELD_STATE_NAME):
            raise KeyError(
                f"GenerationGraph tick_entry '{self._tick_entry}' must be a declared non-sentinel state "
                f"(known: {sorted(self._states)})."
            )
        for name, state in self._states.items():
            for trans in state.transitions:
                if trans.next_state not in self._states:
                    raise KeyError(
                        f"State '{name}' transitions to undeclared state "
                        f"'{trans.next_state}' (known states: {sorted(self._states)})."
                    )
        self._done_sentinel: str = DONE_STATE_NAME
        self._tick_yield_sentinel: str = TICK_YIELD_STATE_NAME

        # Runtime state — reset before each generate call.
        self._current: str = self._initial

    def validate_modules(self, modules: Mapping[str, Any]) -> None:
        """Every endpoint must name one of ``modules`` and an existing method on it."""
        validate_graph_modules(self._node_pool.values(), modules)

    def reset(self) -> None:
        """Reset FSM to the initial state for a new generation request."""
        self._current = self._initial

    def is_done(self) -> bool:
        """Return True when the FSM has reached the framework-injected terminal state."""
        return self._current == self._done_sentinel

    def is_tick_yielded(self) -> bool:
        """Return True when a Tick-Driven FSM has paused at the end of a tick."""
        return self._current == self._tick_yield_sentinel

    def is_stopped(self) -> bool:
        """Return True when the FSM has either terminated (``done``) or paused (``tick_yield``)."""
        return self.is_done() or self.is_tick_yielded()

    def resume_tick(self) -> None:
        """Resume a yielded Tick-Driven FSM at ``tick_entry`` without resetting live module state."""
        if not self.is_tick_yielded():
            raise RuntimeError(
                f"GenerationGraph.resume_tick: expected state '{self._tick_yield_sentinel}', got '{self._current}'."
            )
        self._current = self._tick_entry

    def iter_nodes(self, ctx: Dict[str, Any]) -> Iterator[NodeDef]:
        """Yield the nodes to run for ONE iteration of the current state body.

        Selection only — the graph never runs a model forward. The caller
        executes each yielded ``NodeDef`` and mutates ``ctx`` in place; this
        generator reads the mutated ``ctx`` *after* each yield to honour a
        terminating ``module_signal`` (it stops yielding) and the body's
        feed-forward fan-in gating. Mirror of
        :meth:`TrainingGraph.iter_nodes` (which yields a whole training pass).

        Algorithm (topological body execution, see module-doc §"body"):

        1. Compute ``pending[X]`` = number of feed-forward body edges with
           ``to: X`` for every node ``X`` in the body's node sequence. Nodes
           with ``pending == 0`` are body sources — they run on first sight as
           ``edge.from_``.
        2. Walk ``state.body`` edges in declaration order. For each edge ``e``:

           a. If ``e.from_`` hasn't run yet, yield it now. (If it still has
              unprocessed in-body fan-in, that's a body-ordering bug — raise.)
           b. If the just-run node raised a terminating ``module_signal``, stop.
           c. Decrement ``pending[e.to]`` so a downstream node becomes runnable
              once its later ``from_`` appearance is reached.

        ``end`` is a virtual sink and is never yielded; an edge with ``to: end``
        only pins its ``from_`` node into the active set. The same node never
        re-runs within one body iteration.

        Bare nodes default to ``generate``; dotted ``module.method`` nodes keep
        the parsed method on :class:`NodeDef`.
        """
        state = self._current_state
        executed: set = set()

        # A signal is one-shot per body pass, and this pass owns the clearing.
        # :meth:`maybe_transition` pops the signal it acts on, but it runs
        # between passes and only when some transition matches. A state that
        # stays put until one named signal fires — every AR decode loop — has
        # no `default` to fall through, so a signal it does not watch survives
        # into here and stops the body after its first node, on this pass and
        # every pass after it, until `max_new_tokens` runs out.
        ctx.pop(FSM_SIGNAL_KEY, None)

        # Per-node first appearance as `from_` in body — distinguishes
        # **feed-forward** edges (with `to: X` *before* X's first `from_`
        # position; these must complete before X runs) from
        # **post-execution feedback** edges (after; they only update ctx
        # for the next iteration / state).  Nodes that never appear as
        # `from_` in body get ``len(body)`` so every incoming edge
        # counts as feed-forward — this is the "to-only sink" case
        # (e.g. ``module_B`` in a body ``[module_A → module_B, module_B → end]``
        # — the sink edge is what triggers ``module_B``).
        first_from_idx: Dict[str, int] = {}
        for i, e in enumerate(state.body):
            if not is_end(e.from_) and e.from_ not in first_from_idx:
                first_from_idx[e.from_] = i

        # Feed-forward fan-in count per node (only edges before the
        # node's first `from_` appearance).  Used to gate execution and
        # to detect body-order bugs (a node about to run as `from_`
        # whose pending > 0 means an upstream feed-forward edge appears
        # later than expected).
        pending: Dict[str, int] = dict.fromkeys(state.node_sequence, 0)
        for i, e in enumerate(state.body):
            if is_end(e.to):
                continue
            fi = first_from_idx.get(e.to, len(state.body))
            if i < fi:
                pending[e.to] += 1

        for i, edge in enumerate(state.body):
            # 1. Select the source node (idempotent for repeated `from_`).
            name = edge.from_
            if not is_end(name) and name not in executed:
                if pending.get(name, 0) > 0:
                    raise RuntimeError(
                        f"FSM step (state '{state.name}'): node '{name}' is being "
                        f"executed before all of its feed-forward in-body inputs have "
                        f"been routed (pending={pending[name]}). Re-order the body "
                        f"so every edge feeding '{name}' precedes its first "
                        f"appearance as a source."
                    )
                executed.add(name)
                yield self._node_pool[name]

            # A terminating ``module_signal`` (e.g. ``text_done`` on ``</s>``),
            # written by the node the caller just ran, means no further nodes in
            # this body should run — the transition is evaluated in
            # :meth:`maybe_transition` after this generator is exhausted.
            if FSM_SIGNAL_KEY in ctx:
                return

            # 2. Decrement the destination's feed-forward pending count so it
            #    becomes runnable once its later `from_` appearance is reached.
            if not is_end(edge.to):
                fi = first_from_idx.get(edge.to, len(state.body))
                if i < fi:
                    pending[edge.to] -= 1

    def maybe_transition(self, context: Dict[str, Any]) -> Optional["FiredTransition"]:
        """Check transitions for the current state.

        Returns a :class:`FiredTransition` (``from_state`` / ``to_state`` /
        ``condition`` description) if a transition fired and the state changed,
        else ``None``. The caller may format a transition trace from the
        returned value.

        ``context["module_signal"]`` is popped before the state switch whichever
        transition fires, not only a ``module_signal`` one. A signal is one-shot
        per body iteration: it is how the node that just ran says "stop this
        body", and :meth:`iter_nodes` reads it as exactly that. A module may
        emit a signal that no condition in the current state names — a decoder
        setting ``image_complete`` in a state that only watches ``text_done`` —
        and the state then leaves on its ``default`` transition. Leaving the key
        behind would spuriously fire any later state that does name that signal.
        (The body pass clears a leftover signal of its own accord, so a stale
        key cannot truncate a later body.)
        """
        state = self._current_state
        for trans in state.transitions:
            if trans.condition.check(context):
                context.pop(FSM_SIGNAL_KEY, None)
                self._transition_to(trans.next_state, context)
                return FiredTransition(
                    from_state=state.name,
                    to_state=trans.next_state,
                    condition=trans.condition.describe(),
                )
        return None

    @property
    def initial_state(self) -> str:
        return self._initial

    @property
    def state_names(self) -> List[str]:
        return list(self._states)

    @property
    def current_state_name(self) -> str:
        return self._current

    def state_node_sequence(self, state_name: str) -> List[str]:
        """Return the derived node-execution sequence for a given state."""
        return list(self._states[state_name].node_sequence)

    def to_mermaid(self, title: Optional[str] = None) -> str:
        """Render the FSM as a Mermaid ``flowchart LR`` with body subgraphs.

        Visual conventions
        ------------------
        Each non-``done`` state is rendered as a labelled subgraph whose
        interior is a mini-flow over the body's topology edges (``to: end`` sink
        edges are filtered out since they don't carry data — they only
        pin a node into the body).  The body's node names inside the
        subgraph are namespaced as ``<state>__<node>`` so the same node
        can appear in multiple states without ID collisions.

        State transitions are thick arrows (``==>``) carrying the firing
        condition (e.g. ``module_signal(start_image_gen)``, ``default``).
        The line weight + simpler label distinguishes them visually from
        the intra-body data edges.

        A small ``▶`` node marks FSM entry; a small ``⏹`` terminal absorbs
        every transition that targets the built-in ``done`` state.  The
        ``done`` state itself is NOT drawn — its body is empty by
        construction (framework-injected, not user-declared), and
        rendering it would just add a redundant box.

        Layout uses ``flowchart LR`` + the ELK renderer so major FSM states
        read left-to-right. State bodies use ``direction TB`` so multi-step
        states stay readable instead of stretching into a single wide strip.
        """
        lines: List[str] = []
        if title:
            lines += ["---", f"title: {title}", "---"]
        lines.append("%%{init: {'flowchart': {'defaultRenderer': 'elk'}}}%%")
        lines.append("flowchart LR")

        done_name = self._done_sentinel
        yield_name = self._tick_yield_sentinel

        # Entry / terminal markers (small circles).
        lines.append('    fsm_start(("▶")):::fsm_start')
        has_done_target = done_name is not None and any(
            trans.next_state == done_name for state in self._states.values() for trans in state.transitions
        )
        if has_done_target:
            lines.append('    fsm_done(("⏹")):::fsm_terminal')
        has_yield_target = yield_name is not None and any(
            trans.next_state == yield_name for state in self._states.values() for trans in state.transitions
        )
        if has_yield_target:
            lines.append('    fsm_tick_yield(("⏸")):::fsm_terminal')

        # Skip built-in sentinel states: empty body, no value.
        drawn: List[str] = []
        for name, state in self._states.items():
            if name in (done_name, yield_name):
                continue
            drawn.append(name)
            lines.append(f"    subgraph state_{name} [{name}]")
            lines.append("        direction TB")
            for n_name in state.node_sequence:
                n = self._node_pool[n_name]
                node_label = f"<i>{n.module}.{n.method}</i>"
                lines.append(f'        {name}__{_mermaid_id(n.name)}["{node_label}"]:::body_node')
            for e in state.body:
                if is_end(e.to):
                    # `to: end` sinks are declarative pins — they don't carry
                    # data, so they don't appear inside the body's mini-flow.
                    continue
                lines.append(f"        {name}__{_mermaid_id(e.from_)} --> {name}__{_mermaid_id(e.to)}")
            lines.append("    end")

        if self._initial in self._states and self._initial not in (done_name, yield_name):
            lines.append(f"    fsm_start ==> state_{self._initial}")

        # State transitions: thick ``==>`` arrows with quoted condition labels.
        for name in drawn:
            for trans in self._states[name].transitions:
                if trans.next_state == done_name:
                    target = "fsm_done"
                elif trans.next_state == yield_name:
                    target = "fsm_tick_yield"
                else:
                    target = f"state_{trans.next_state}"
                cond = trans.condition.describe()
                lines.append(f'    state_{name} ==>|"{cond}"| {target}')

        lines += [
            "    classDef body_node fill:#fff,stroke:#666",
            "    classDef fsm_start fill:#dff,stroke:#06c,stroke-width:2px",
            "    classDef fsm_terminal fill:#eee,stroke:#333,stroke-width:1px,stroke-dasharray:3 3",
        ]
        if self._initial in self._states and self._initial != done_name:
            # Highlight the initial state's subgraph background to mirror the
            # training graph's source-node colouring (light blue accent).
            lines.append(f"    style state_{self._initial} fill:#eef,stroke:#06c,stroke-width:2px")

        return "\n".join(lines)

    @property
    def _current_state(self) -> _State:
        return self._states[self._current]

    def _transition_to(self, next_state: str, context: Dict[str, Any]) -> None:
        self._current = next_state


__all__ = ["DONE_STATE_NAME", "FSM_SIGNAL_KEY", "TICK_YIELD_STATE_NAME", "GenerationGraph", "FiredTransition"]
