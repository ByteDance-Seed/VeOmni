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

import argparse
import dataclasses
import os
import types
from dataclasses import asdict, is_dataclass
from enum import Enum
from functools import partial
from typing import Any, Dict, Literal, Tuple, Type, TypeVar, Union, get_args, get_origin, get_type_hints

import yaml


try:
    from hdfs_io import copy, exists, makedirs  # for internal use only
except ImportError:
    from ..utils.hdfs_io import copy, exists, makedirs

from ..utils import helper, logging


logger = logging.get_logger(__name__)

T = TypeVar("T")


def _string_to_bool(value: Union[bool, str]) -> bool:
    """Converts a string representation of truth to True (1) or False (0)."""
    if isinstance(value, bool):
        return value
    if value.lower() in ("yes", "true", "t", "y", "1"):
        return True
    if value.lower() in ("no", "false", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def _deep_update(source: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively update the source dictionary with the overrides dictionary.
    This ensures nested dictionaries are merged rather than overwritten.

    An empty mapping is a merge of nothing, not an erasure: an override that names
    a key without saying anything under it (``accelerator: {}``, a bare module
    name under ``modules:``) leaves what is already there alone. Lists and scalars
    replace, and an explicit ``None`` still clears.

    A key the source holds as ``None`` counts as absent, so an override's mapping
    fills it in. Saved configs make that the normal case: they serialize every
    field, so an optional block that was never configured comes back as ``null``,
    and a nested override onto it would otherwise be merged into ``None``.
    """
    for key, value in overrides.items():
        if isinstance(value, dict):
            current = source.get(key)
            if not isinstance(current, dict):
                current = {}
            source[key] = _deep_update(current, value)
        else:
            source[key] = value
    return source


def _unwrap_optional(field_type: Any) -> Any:
    """Unwrap only T | None. A mixed union may have a valid non-tuple alternative."""
    if get_origin(field_type) in (Union, types.UnionType):
        args = get_args(field_type)
        if len(args) == 2 and type(None) in args:
            return args[0] if args[1] is type(None) else args[1]
    return field_type


def _is_tuple_type(field_type: Any) -> bool:
    return field_type is tuple or get_origin(field_type) is tuple


def _resolve_field_type(annotation: Any) -> tuple[Any, Any]:
    """Return the field type and, for scalar-or-tuple fields, the unambiguous sequence type."""
    field_type = _unwrap_optional(annotation)
    if get_origin(field_type) not in (Union, types.UnionType):
        return field_type, None
    args = get_args(field_type)
    members = [arg for arg in args if arg is not type(None)]
    tuples = [t for t in members if _is_tuple_type(t)]
    if tuples:
        scalars = [t for t in members if t in (str, int, float, bool) or get_origin(t) is Literal]
        if len(scalars) == len(members) - 1:
            return (scalars[0] if len(scalars) == 1 else field_type), tuples[0]
        return field_type, None
    # Preserve the legacy first converter for fields such as Union[bool, str, None].
    return (members[0] if type(None) in args else field_type), None


class _ScalarOrTupleAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        # One CLI token selects the scalar. Only a boolean flag may omit its value.
        value = values[0] if len(values) == 1 else values or True
        setattr(namespace, self.dest, value)


def _argparse_elem_type(elem_type: Any) -> Any:
    """Return the argparse ``type`` callable for a list/tuple element type, if any."""
    elem_type = _unwrap_optional(elem_type)
    if elem_type is Any:
        return None
    if elem_type is bool:
        return _string_to_bool
    if isinstance(elem_type, type):
        return elem_type
    return None


def _matches_union_member(member: Any, value: Any) -> bool:
    if get_origin(member) is Literal:
        # Literal[1] must not match True, even though True == 1.
        return any(type(value) is type(choice) and value == choice for choice in get_args(member))
    return member is Any or type(value) is member


def _coerce_tuple_element(elem_type: Any, value: Any, elem_path: str) -> Any:
    if elem_type is None or elem_type is type(None):
        if value is None:
            return None
        raise ValueError(f"Expected None for {elem_path}, got {value!r}")
    origin = get_origin(elem_type)
    if origin is Literal:
        if _matches_union_member(elem_type, value):
            return value
        # CLI tokens may still be strings, especially in heterogeneous tuples.
        if isinstance(value, str):
            for choice in get_args(elem_type):
                if type(choice) not in (bool, int, float):
                    continue
                try:
                    if _coerce_tuple_element(type(choice), value, elem_path) == choice:
                        return choice
                except ValueError:
                    continue
        raise ValueError(f"Expected {elem_type} for {elem_path}, got {value!r}")
    if origin is list:
        if not isinstance(value, list):
            raise ValueError(f"Expected list for {elem_path}, got {value!r}")
        args = get_args(elem_type)
        return [_coerce_tuple_element(args[0], v, f"{elem_path}[{i}]") for i, v in enumerate(value)] if args else value
    if _is_tuple_type(elem_type):
        return _coerce_tuple_value(elem_type, value, elem_path)
    if origin in (Union, types.UnionType):
        members = get_args(elem_type)
        # Preserve an exact match before trying conversions. str(value) would accept any YAML object.
        if any(_matches_union_member(member, value) for member in members):
            return value
        for member in members:
            if member in (str, type(None)):
                continue
            if not isinstance(member, type) and get_origin(member) not in (Literal, list, tuple):
                continue
            try:
                return _coerce_tuple_element(member, value, elem_path)
            except ValueError:
                continue
        raise ValueError(f"Expected {elem_type} for {elem_path}, got {value!r}")
    if elem_type is Any or not isinstance(elem_type, type):
        return value
    if elem_type is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            try:
                return _string_to_bool(value)
            except argparse.ArgumentTypeError as exc:
                raise ValueError(f"Invalid value for {elem_path}: {value!r}") from exc
        raise ValueError(f"Expected bool for {elem_path}, got {type(value).__name__}: {value!r}")
    if value is None:
        raise ValueError(f"Expected {elem_type.__name__} for {elem_path}, got None")
    if elem_type is str and isinstance(value, (dict, list, tuple, set)):
        raise ValueError(f"Expected str for {elem_path}, got {type(value).__name__}")
    if elem_type in (int, float) and isinstance(value, bool):
        raise ValueError(f"Expected {elem_type.__name__} for {elem_path}, got bool: {value!r}")
    if elem_type is int and isinstance(value, float):
        raise ValueError(f"Expected int for {elem_path}, got float: {value!r}")
    if isinstance(value, elem_type):
        return value
    try:
        return elem_type(value)
    except (TypeError, ValueError) as exc:
        if issubclass(elem_type, Enum) and isinstance(value, str):
            # An integer-valued Enum rejects CLI strings even when the numeric value exists.
            for member in elem_type:
                if str(member.value) == value:
                    return member
        raise ValueError(f"Invalid value for {elem_path}: {value!r}") from exc


def _coerce_tuple_value(field_type: Any, raw_value: Any, dotted_name: str) -> tuple:
    if not isinstance(raw_value, (list, tuple)):
        raise ValueError(f"Expected a sequence for {dotted_name}, got {type(raw_value).__name__}: {raw_value!r}")

    # Both bare tuple and tuple[()] have no type args. Only the latter requires zero values.
    if field_type in (tuple, Tuple):
        return tuple(raw_value)
    type_args = get_args(field_type)
    if len(type_args) == 2 and type_args[1] is Ellipsis:
        return tuple(
            _coerce_tuple_element(type_args[0], item, f"{dotted_name}[{idx}]") for idx, item in enumerate(raw_value)
        )
    if len(raw_value) != len(type_args):
        raise ValueError(f"Expected {len(type_args)} values for {dotted_name}, got {len(raw_value)}: {raw_value!r}")
    return tuple(
        _coerce_tuple_element(elem_type, item, f"{dotted_name}[{idx}]")
        for idx, (elem_type, item) in enumerate(zip(type_args, raw_value, strict=True))
    )


# --- Recursive Argument Generation ---
def _add_arguments_recursive(parser: argparse.ArgumentParser, cls: Type[Any], prefix: str = ""):
    """
    Recursively traverse the Dataclass fields and generate arguments in the format
    --prefix.field.subfield for argparse.
    """
    try:
        type_hints = get_type_hints(cls)
    except Exception:
        type_hints = {}

    for field_info in dataclasses.fields(cls):
        field_name = field_info.name
        arg_name = f"{prefix}.{field_name}" if prefix else field_name

        field_type, tuple_alternative = _resolve_field_type(type_hints.get(field_name, field_info.type))

        if is_dataclass(field_type):
            _add_arguments_recursive(parser, field_type, prefix=arg_name)
        else:
            kwargs = {}
            if tuple_alternative is not None:
                kwargs["nargs"] = "*" if field_type is bool else "+"
                kwargs["action"] = _ScalarOrTupleAction
            elif isinstance(field_type, type) and issubclass(field_type, Enum):
                kwargs["choices"] = [e.value for e in field_type]
                kwargs["type"] = type(list(field_type)[0].value)
            elif field_type is bool:
                kwargs["type"] = _string_to_bool
                kwargs["nargs"] = "?"
                kwargs["const"] = True
            # Handle List (Simple handling, no deep recursion for lists of objects)
            elif get_origin(field_type) is list:
                kwargs["nargs"] = "+"
                list_item_type = get_args(field_type)[0]
                elem_callable = _argparse_elem_type(list_item_type)
                if elem_callable is not None:
                    kwargs["type"] = elem_callable
            elif _is_tuple_type(field_type):
                type_args = get_args(field_type)
                variadic = len(type_args) == 2 and type_args[1] is Ellipsis
                kwargs["nargs"] = "*" if not type_args or variadic else len(type_args)
                if type_args and (variadic or len(set(type_args)) == 1):
                    elem_callable = _argparse_elem_type(type_args[0])
                    # Defer enums and other structured types to the shared CLI/YAML conversion.
                    if elem_callable in (int, float, str, _string_to_bool):
                        kwargs["type"] = elem_callable
            elif get_origin(field_type) is Literal:
                kwargs["choices"] = list(get_args(field_type))
                kwargs["type"] = type(get_args(field_type)[0])
            elif get_origin(field_type) in (Union, types.UnionType):
                # A union is not itself an argparse converter. Validate the token against its members.
                kwargs["type"] = partial(_coerce_tuple_element, field_type, elem_path=arg_name)
            else:
                kwargs["type"] = field_type

            if field_info.metadata and "help" in field_info.metadata:
                kwargs["help"] = field_info.metadata["help"]

            kwargs["default"] = argparse.SUPPRESS

            parser.add_argument(f"--{arg_name}", **kwargs)


def _reject_unknown_keys(cls: Type[Any], config_dict: Dict[str, Any], path: str) -> None:
    """Fail on config keys the dataclass does not declare.

    Silently dropping them is how a moved knob keeps its old default while the
    config still looks like it sets something.
    """
    known = {field_info.name for field_info in dataclasses.fields(cls)}
    unknown = [key for key in config_dict if key not in known]
    if not unknown:
        return

    problems = []
    for key in unknown:
        dotted = f"{path}.{key}" if path else key
        problems.append(f"  {dotted} is not a field of {cls.__name__} (known: {', '.join(sorted(known))})")

    raise ValueError("Invalid configuration keys:\n" + "\n".join(problems))


def _instantiate_recursive(cls: Type[T], config_dict: Dict[str, Any], path: str = "") -> T:
    """
    Recursively convert a dictionary into Dataclass instances.
    This triggers __post_init__ validation at every level.
    """
    if not is_dataclass(cls):
        return config_dict

    _reject_unknown_keys(cls, config_dict, path)

    try:
        type_hints = get_type_hints(cls)
    except Exception:
        type_hints = {}

    field_values = {}
    for field_info in dataclasses.fields(cls):
        field_name = field_info.name

        # If the key is not in the config dict, skip it.
        # The dataclass will use its defined default_factory or default value.
        if field_name not in config_dict:
            continue

        raw_value = config_dict[field_name]

        # Prefer resolved type hint
        annotation = type_hints.get(field_name, field_info.type)
        field_type, tuple_alternative = _resolve_field_type(annotation)
        child_path = f"{path}.{field_name}" if path else field_name

        # If the field expects a Dataclass and we have a dict, recurse
        if is_dataclass(field_type) and isinstance(raw_value, dict):
            field_values[field_name] = _instantiate_recursive(field_type, raw_value, child_path)
        elif _is_tuple_type(field_type) or tuple_alternative is not None:
            if (
                raw_value is None
                and get_origin(annotation) in (Union, types.UnionType)
                and type(None) in get_args(annotation)
            ):
                field_values[field_name] = None
            else:
                if tuple_alternative is not None and isinstance(raw_value, (list, tuple)):
                    field_type = tuple_alternative
                field_values[field_name] = _coerce_tuple_element(field_type, raw_value, child_path)
        else:
            field_values[field_name] = raw_value

    return cls(**field_values)


# --- Main Entry Point ---
def parse_args(root_class: Type[T], argv: list[str] | None = None) -> T:
    """
    Parses arguments from both a YAML configuration file and Command Line Arguments.
    CLI arguments override YAML configurations.
    """
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("config_file", nargs="?", help="Path to YAML config file")
    _add_arguments_recursive(parser, root_class)
    args = parser.parse_args(argv)

    final_config = {}

    if (
        hasattr(args, "config_file")
        and args.config_file
        and (args.config_file.endswith(".yaml") or args.config_file.endswith(".yml"))
    ):
        with open(args.config_file) as f:
            yaml_config = yaml.safe_load(f)
            if yaml_config:
                final_config = yaml_config

    cli_config = {}
    for key, value in vars(args).items():
        if key == "config_file":
            continue

        keys = key.split(".")
        current_level = cli_config
        for _i, k in enumerate(keys[:-1]):
            if k not in current_level:
                current_level[k] = {}
            current_level = current_level[k]
        current_level[keys[-1]] = value

    final_config = _deep_update(final_config, cli_config)

    return _instantiate_recursive(root_class, final_config)


class _ArgsDumper(yaml.SafeDumper):
    """Serialize enum values without changing the global PyYAML representers."""


_ArgsDumper.add_multi_representer(Enum, lambda dumper, member: dumper.represent_data(member.value))


def save_args(args: T, output_path: str) -> None:
    """
    Saves arguments to a yaml file.

    Args:
        args (dataclass): The arguments object.
        output_path (str): The destination path (supports HDFS if configured).
    """
    if output_path.startswith("hdfs://"):
        local_dir = helper.get_cache_dir()
        remote_dir = output_path
    else:
        logger.warning_once("Recommend to use hdfs path or hdfs_fuse path as the output path.")
        local_dir = output_path
        remote_dir = None

    os.makedirs(local_dir, exist_ok=True)
    local_path = os.path.join(local_dir, "veomni_cli.yaml")

    # Save as YAML
    with open(local_path, "w") as f:
        yaml.dump(asdict(args), f, Dumper=_ArgsDumper, default_flow_style=False)

    if remote_dir is not None:
        if not exists(remote_dir):
            makedirs(remote_dir)

        remote_path = os.path.join(remote_dir, "veomni_cli.yaml")
        copy(local_path, helper.convert_hdfs_fuse_path(remote_path))
