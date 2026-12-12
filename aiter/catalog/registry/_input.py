# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Operation inputs and the role each tensor field plays.

An operation's input is a frozen dataclass whose fields are the operation's
parameters. A tensor field is read-only unless ``tensor_field`` gives it a role:

- ``"in"``: read only; tests require it unchanged. The default.
- ``"out"``: a caller's buffer the operation writes; its contents before the
  call are unspecified, so tests fill it with NaN first.
- ``"in_out"``: read, then written.
- ``"scratch"``: workspace whose contents are unspecified before and after.

``op_input_dataclass`` is ``dataclass(frozen=True)`` plus a check of the roles. It is a
dataclass transform, so type checkers treat ``tensor_field`` like
``dataclasses.field`` and still see which fields are required.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from collections.abc import Iterable
from typing import Any, Literal, TypeVar

import torch
from typing_extensions import dataclass_transform

TensorRole = Literal["in", "out", "in_out", "scratch"]
TENSOR_ROLES: tuple[TensorRole, ...] = typing.get_args(TensorRole)

T = TypeVar("T")

_ROLE_KEY = "aiter.catalog.tensor_role"


def tensor_field(role: TensorRole, *, default: Any = dataclasses.MISSING) -> Any:
    """A field of an ``op_input_dataclass`` class with a tensor role, ``default`` as in ``dataclasses.field``."""
    if role not in TENSOR_ROLES:
        raise ValueError(f"{role!r} is not one of {TENSOR_ROLES}")
    return dataclasses.field(default=default, metadata={_ROLE_KEY: role})


@dataclass_transform(frozen_default=True, field_specifiers=(tensor_field,))
def op_input_dataclass(cls: type[T]) -> type[T]:
    """Make ``cls`` a frozen dataclass whose fields may carry tensor roles."""
    data_cls = dataclasses.dataclass(frozen=True)(cls)
    hints = typing.get_type_hints(data_cls)
    for f in dataclasses.fields(data_cls):
        if _ROLE_KEY in f.metadata and not _is_tensor_type(hints[f.name]):
            raise TypeError(
                f"{cls.__name__}.{f.name} has the tensor role "
                f"{f.metadata[_ROLE_KEY]!r} but is typed {hints[f.name]!r}"
            )
    return data_cls


def tensor_roles(input_type: Any) -> dict[str, TensorRole]:
    """The role of each field of an input dataclass; empty for any other type."""
    if not (dataclasses.is_dataclass(input_type) and isinstance(input_type, type)):
        return {}
    return {
        f.name: f.metadata.get(_ROLE_KEY, "in") for f in dataclasses.fields(input_type)
    }


def fields_with_roles(op_input: Any, roles: Iterable[TensorRole]) -> list[Any]:
    """The values of ``op_input``'s fields with one of ``roles``.

    An input that is not a dataclass is one read-only value.
    """
    wanted = set(roles)
    by_field = tensor_roles(type(op_input))
    if not by_field:
        return [op_input] if "in" in wanted else []
    return [
        getattr(op_input, name) for name, role in by_field.items() if role in wanted
    ]


def _is_tensor_type(hint: Any) -> bool:
    if hint is torch.Tensor:
        return True
    if typing.get_origin(hint) in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(hint) if a is not type(None)]
        return bool(args) and all(a is torch.Tensor for a in args)
    return False
