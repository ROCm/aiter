# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""How a kernel instance is written as a string and read back.

Tuned configuration files store instances as strings, so every instance type
must round-trip: ``from_str(to_str(i)) == i``, with distinct instances giving
distinct strings. A type that defines a ``to_str()`` method and a ``from_str()``
classmethod uses them. Otherwise a default is derived from the type:

- a dataclass: ``field=value`` pairs in field order, joined by ``;``, each value
  written according to its annotation: ``bool``, ``int``, ``float``, ``str``, an
  ``Enum``, a ``Literal``, or a tuple of ``int`` written as ``64x32``;
- ``int``, ``str`` or an ``Enum`` subclass: the value itself.

Default names contain no commas, so they fit in a CSV column.

These are a type's names. A kernel stores an instance under its own name
followed by the type's name (see ``KernelEntry.instance_to_str``), unless the
type sets ``names_identify_kernel = True``: then the type's names are stored as
they are, which keeps the names that existing tuned files already use.
"""

from __future__ import annotations

import dataclasses
import enum
import functools
import typing
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Generic, Literal, TypeVar

Instance = TypeVar("Instance")

_FIELD_SEPARATOR = ";"
_KEY_SEPARATOR = "="
_RESERVED = (_FIELD_SEPARATOR, _KEY_SEPARATOR, ",")


@dataclass(frozen=True)
class InstanceNames(Generic[Instance]):
    to_str: Callable[[Instance], str]
    from_str: Callable[[str], Instance]
    identifies_kernel: bool = False


@functools.cache
def instance_names(instance_type: Any) -> InstanceNames[Any]:
    """The string conversions for ``instance_type``; raises ``TypeError`` if it has none."""
    to_str = getattr(instance_type, "to_str", None)
    from_str = getattr(instance_type, "from_str", None)
    if callable(to_str) and callable(from_str):
        identifies_kernel = bool(getattr(instance_type, "names_identify_kernel", False))
        return InstanceNames(
            lambda instance: instance.to_str(), from_str, identifies_kernel
        )

    if dataclasses.is_dataclass(instance_type) and isinstance(instance_type, type):
        return _dataclass_names(instance_type)

    names = _scalar_names(instance_type)
    if names is None:
        raise TypeError(
            f"{instance_type!r} has no default instance names; define a to_str() "
            "method and a from_str() classmethod"
        )
    return names


def _dataclass_names(instance_type: type) -> InstanceNames[Any]:
    hints = typing.get_type_hints(instance_type)
    fields = [f for f in dataclasses.fields(instance_type) if f.init]
    field_names: dict[str, InstanceNames[Any]] = {}
    for f in fields:
        names = _scalar_names(hints[f.name])
        if names is None:
            raise TypeError(
                f"{instance_type.__name__}.{f.name}: {hints[f.name]!r} has no default "
                f"instance name; give {instance_type.__name__} a to_str() method and "
                "a from_str() classmethod"
            )
        field_names[f.name] = names

    def to_str(instance: Any) -> str:
        return _FIELD_SEPARATOR.join(
            f"{name}{_KEY_SEPARATOR}{names.to_str(getattr(instance, name))}"
            for name, names in field_names.items()
        )

    def from_str(text: str) -> Any:
        pairs = [p.split(_KEY_SEPARATOR, 1) for p in text.split(_FIELD_SEPARATOR) if p]
        if any(len(pair) != 2 for pair in pairs):
            raise ValueError(f"{text!r} is not a {instance_type.__name__} name")

        values = dict(pairs)
        if values.keys() != field_names.keys():
            raise ValueError(
                f"{text!r} names fields {sorted(values)}, "
                f"{instance_type.__name__} has {sorted(field_names)}"
            )
        return instance_type(
            **{name: field_names[name].from_str(v) for name, v in values.items()}
        )

    return InstanceNames(to_str, from_str)


def _scalar_names(tp: Any) -> InstanceNames[Any] | None:
    if tp is bool:
        return InstanceNames(lambda v: "true" if v else "false", _parse_bool)
    if tp is int:
        return InstanceNames(str, int)
    if tp is float:
        return InstanceNames(repr, float)
    if tp is str:
        return InstanceNames(_checked_str, _checked_str)
    if isinstance(tp, type) and issubclass(tp, enum.Enum):
        return InstanceNames(lambda v: v.name, lambda text: tp[text])
    if typing.get_origin(tp) is Literal:
        return _literal_names(typing.get_args(tp))
    if typing.get_origin(tp) is tuple and _is_int_tuple(typing.get_args(tp)):
        return InstanceNames(
            lambda v: "x".join(str(i) for i in v),
            lambda text: tuple(int(i) for i in text.split("x")) if text else (),
        )
    return None


def _literal_names(values: tuple[Any, ...]) -> InstanceNames[Any] | None:
    name_of: dict[Any, str] = {}
    for value in values:
        names = _scalar_names(type(value))
        if names is None:
            return None
        name_of[value] = names.to_str(value)
    by_name = {name: value for value, name in name_of.items()}

    def from_str(text: str) -> Any:
        if text not in by_name:
            raise ValueError(f"{text!r} is not one of {sorted(by_name)}")
        return by_name[text]

    return InstanceNames(lambda v: name_of[v], from_str)


def _is_int_tuple(args: tuple[Any, ...]) -> bool:
    if len(args) == 2 and args[1] is Ellipsis:
        return args[0] is int
    return bool(args) and all(a is int for a in args)


def _parse_bool(text: str) -> bool:
    if text not in ("true", "false"):
        raise ValueError(f"{text!r} is not true or false")
    return text == "true"


def _checked_str(text: str) -> str:
    if any(sep in text for sep in _RESERVED):
        raise ValueError(f"{text!r} contains one of {_RESERVED}")
    return text
