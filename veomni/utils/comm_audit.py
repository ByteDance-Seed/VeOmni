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

"""Bounded-window inspection of collective routes and local input payload sizes."""

from contextlib import ExitStack
from functools import wraps

import torch
import torch.distributed as dist
from torch.utils._python_dispatch import TorchDispatchMode

from ..distributed import parallel_state


# (input position, input keyword, group position) in the public APIs.
_PYTHON_OPS = {
    "all_reduce": (0, "tensor", 2),
    "all_gather_into_tensor": (1, "input_tensor", 2),
    "all_gather": (1, "tensor", 2),
    "reduce_scatter_tensor": (1, "input", 3),
    "reduce_scatter": (1, "input_list", 3),
    "all_to_all_single": (1, "input", 4),
    "all_to_all": (1, "input_tensor_list", 2),
    "broadcast": (0, "tensor", 2),
    "barrier": (None, None, 0),
}
_FUNCTIONAL_OPS = {
    torch.ops._c10d_functional.all_reduce.default: ("all_reduce", 2),
    torch.ops._c10d_functional.all_gather_into_tensor.default: ("all_gather_into_tensor", 2),
    torch.ops._c10d_functional.reduce_scatter_tensor.default: ("reduce_scatter_tensor", 3),
    torch.ops._c10d_functional.all_to_all_single.default: ("all_to_all_single", 3),
}
if hasattr(torch.ops._c10d_functional, "all_reduce_"):
    _FUNCTIONAL_OPS[torch.ops._c10d_functional.all_reduce_.default] = ("all_reduce", 2)
_BASE_MESH_NAMES = (
    "fsdp",
    "dp",
    "dp_replicate",
    "dp_shard",
    "dp_shard_sp",
    "sp",
    "ulysses",
    "cp",
)


def _mesh_groups():
    for module, state in parallel_state._PARALLEL_STATE_REGISTRY.items():
        prefix = "" if module in ("base", "default", None) else f"{module}:"
        for mesh in _BASE_MESH_NAMES:
            if mesh == "dp_replicate" and not getattr(state, "dp_replicate_enabled", True):
                continue
            group = getattr(state, f"{mesh}_group", None)
            if group is not None:
                yield group, prefix + mesh

        extra_sizes = getattr(state, "extra_parallel_sizes", None)
        extra_names = getattr(state, "extra_parallel_names", None)
        if not extra_names:
            extra_names = tuple(extra_sizes.keys()) if isinstance(extra_sizes, dict) else ("ep",)
        fsdp_meshes = getattr(state, "extra_parallel_fsdp_device_mesh", None) or {}
        flat_meshes = getattr(state, "extra_parallel_flat_device_mesh", None) or {}
        for para in extra_names:
            if isinstance(extra_sizes, dict) and extra_sizes.get(para, 1) <= 1:
                continue
            para_group = None
            if hasattr(state, "extra_parallel_group"):
                para_mesh = fsdp_meshes.get(para)
                if para_mesh is not None:
                    para_group = para_mesh[para].get_group()
            if para_group is None and para == "ep":
                para_group = getattr(state, "ep_group", None)
            if para_group is not None:
                yield para_group, f"{prefix}{para}"

            fsdp_mesh = fsdp_meshes.get(para)
            fsdp_group = (
                fsdp_mesh.get_group(f"{para}_fsdp")
                if fsdp_mesh is not None
                else getattr(state, f"{para}_fsdp_group", None)
            )
            if fsdp_group is not None:
                yield fsdp_group, f"{prefix}{para}_fsdp"

            flat_mesh = flat_meshes.get(para)
            flat_group = flat_mesh.get_group() if flat_mesh is not None else getattr(state, f"{para}_flat_group", None)
            if flat_group is not None:
                yield flat_group, f"{prefix}{para}_flat"


def _arg(args, kwargs, index, key):
    return args[index] if len(args) > index else kwargs.get(key)


def _split_stats(args, kwargs, offset):
    """Classify both send and receive splits without reading accelerator data."""
    mode = "implicit_equal"
    skew = 1.0
    for i, key in enumerate(("output_split_sizes", "input_split_sizes"), offset):
        sizes = _arg(args, kwargs, i, key)
        if isinstance(sizes, torch.Tensor):
            if sizes.device.type != "cpu":
                return "unknown", None
            sizes = sizes.tolist()
        if not sizes:
            continue
        largest = max(sizes)
        if min(sizes) != largest:
            mode = "explicit_variable"
            skew = max(skew, largest * len(sizes) / sum(sizes))
        elif mode == "implicit_equal":
            mode = "explicit_uniform"
    return mode, skew


class _FunctionalAuditMode(TorchDispatchMode):
    def __init__(self, auditor):
        super().__init__()
        self.auditor = auditor

    @classmethod
    def ignore_compile_internals(cls):
        # Count runtime dispatch, not tracing or compiler-internal fake ops.
        return True

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        spec = _FUNCTIONAL_OPS.get(func)
        if spec is not None and not self.auditor._inside_python:
            name, group_pos = spec
            group = _arg(args, kwargs or {}, group_pos, "group_name")
            tensor = _arg(args, kwargs or {}, 0, "input")
            self.auditor._record(name, group, tensor, "c10d_functional", args, kwargs or {}, 1)
        return func(*args, **(kwargs or {}))


class CommAuditor:
    """Install only during the audit window; exit restores both public aliases and dispatch."""

    def __init__(self):
        self._stack = None
        self._inside_python = False
        self._routes = {}
        self._groups = {}
        self._names = {}

    def group_name(self, group):
        if group is None or group is dist.group.WORLD:
            return "world"
        if isinstance(group, str):
            return self._names.get(group, "unregistered_pg")
        return self._groups.get(id(group), "unregistered_pg")

    def _record(self, name, group, tensor, path, args, kwargs, offset):
        if tensor is None:
            size = 0
        elif isinstance(tensor, (tuple, list)):
            size = sum(t.numel() * t.element_size() for t in tensor)
        else:
            size = tensor.numel() * tensor.element_size()
        bucket = 1 << (size.bit_length() - 1) if size else 0
        mode, skew = _split_stats(args, kwargs, offset) if name == "all_to_all_single" else (None, None)
        label = self.group_name(group)
        key = (label, name, bucket, path, mode)
        row = self._routes.get(key)
        if row is None:
            row = self._routes[key] = {
                "group_name": label,
                "op_name": name,
                "byte_bucket": bucket,
                "dispatch_path": path,
                "calls": 0,
                "bytes": 0,
            }
            if mode is not None:
                row["split_mode"] = mode
        row["calls"] += 1
        row["bytes"] += size
        if skew is not None:
            row["max_over_mean_split"] = max(skew, row.get("max_over_mean_split", 0))

    def _wrap(self, name, original):
        index, keyword, group_pos = _PYTHON_OPS[name]

        @wraps(original)
        def wrapped(*args, **kwargs):
            if self._inside_python:
                return original(*args, **kwargs)
            tensor = _arg(args, kwargs, index, keyword) if index is not None else None
            group = _arg(args, kwargs, group_pos, "group")
            self._record(name, group, tensor, "c10d_python", args, kwargs, 2)
            # Some Python entry points call another alias or a functional op.
            self._inside_python = True
            try:
                return original(*args, **kwargs)
            finally:
                self._inside_python = False

        return wrapped

    def install(self):
        if self._stack is not None:
            return
        self._groups.clear()
        self._names.clear()
        if dist.group.WORLD is not None:
            self._names[dist.group.WORLD.group_name] = "world"
        for group, label in _mesh_groups():
            self._groups.setdefault(id(group), label)
            name = getattr(group, "group_name", None)
            if name is not None:
                self._names.setdefault(name, label)

        # A partial installation must also restore any already replaced aliases.
        with ExitStack() as stack:
            stack.enter_context(_FunctionalAuditMode(self))
            for api in (dist, dist.distributed_c10d):
                for name in _PYTHON_OPS:
                    original = getattr(api, name)
                    setattr(api, name, self._wrap(name, original))
                    stack.callback(setattr, api, name, original)
            self._stack = stack.pop_all()

    def uninstall(self):
        if self._stack is not None:
            stack, self._stack = self._stack, None
            stack.close()

    def __enter__(self):
        self.install()
        return self

    def __exit__(self, *exc):
        self.uninstall()

    def summary(self):
        """Compact, serializable rank-local counts. Bytes refer to input, not wire traffic."""
        routes = [dict(row) for row in self._routes.values()]
        return {
            "calls": sum(row["calls"] for row in routes),
            "bytes": sum(row["bytes"] for row in routes),
            "small_lt4kb_calls": sum(row["calls"] for row in routes if row["byte_bucket"] < 4096),
            "a2a_bytes": sum(row["bytes"] for row in routes if row["op_name"] in ("all_to_all", "all_to_all_single")),
            "a2a_variable_max_over_mean": max(
                (row["max_over_mean_split"] for row in routes if row.get("split_mode") == "explicit_variable"),
                default=1.0,
            ),
            "routes": routes,
        }
