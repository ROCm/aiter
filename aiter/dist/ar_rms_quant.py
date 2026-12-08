# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The quant epilogues of the fused all-reduce + RMSNorm, defined in one place.

A caller names an epilogue by ``(quant_type, quant_dtype)``: ``quant_type`` is
the quant block (a ``QuantType`` or its name) or a format name, ``quant_dtype``
the element type. ``canonical_quant_type`` reduces the pair to a trace-safe route
key ("per_token" / "per_group" / "mxfp4" / "mxfp8"), which the communicator
routes by. A group quant also has a spec here (``GROUP_QUANTS``): its group
size, element type and scale type, which shape the torch.compile op's fake, the
route and the Lamport wrapper.

A new epilogue is an entry in ``QUANTS`` (and, for a group quant, in
``GROUP_QUANTS``), plus the kernels that have it.
"""

from typing import NamedTuple

import torch

from aiter.ops.enum import QuantType
from aiter.utility.dtypes import fp4x2, fp8, fp8_e8m0

# Granularity names (and QuantType.per_Token / per_1x128 / per_128x128 / per_1x32).
GRANULARITY_ALIASES = {
    "per_token": "per_token",
    "per-token": "per_token",
    "per_group": "per_1x128",
    "per-group": "per_1x128",
    "per_1x128": "per_1x128",
    "per_1x32": "per_1x32",
}
# Format names: a granularity and an element type.
FORMAT_ALIASES = {
    "fp8": ("per_token", fp8),
    "fp8_per_token": ("per_token", fp8),
    "per_token_fp8": ("per_token", fp8),
    "fp8_per_group": ("per_1x128", fp8),
    "per_group_fp8": ("per_1x128", fp8),
    "fp4": ("per_1x32", fp4x2),
    "fp4_e2m1": ("per_1x32", fp4x2),
    "mx_fp4": ("per_1x32", fp4x2),
    "mxfp4": ("per_1x32", fp4x2),
    "mxfp8": ("per_1x32", fp8),
}
# The supported (granularity, element type) pairs and the route each takes.
QUANTS = {
    ("per_token", fp8): "per_token",
    ("per_1x128", fp8): "per_group",
    ("per_1x32", fp4x2): "mxfp4",
    ("per_1x32", fp8): "mxfp8",
}
# quant_dtype left out: the element type each granularity meant before it.
DEFAULT_DTYPE = {"per_token": fp8, "per_1x128": fp8, "per_1x32": fp4x2}
# Every quant_type string by the route it takes with quant_dtype left out.
QUANT_ALIASES = {
    **{
        name: QUANTS[(granularity, DEFAULT_DTYPE[granularity])]
        for name, granularity in GRANULARITY_ALIASES.items()
    },
    **{name: QUANTS[fmt] for name, fmt in FORMAT_ALIASES.items()},
}


class GroupQuant(NamedTuple):
    """Values of ``quant_dtype``, one ``scale_dtype`` scale per ``group_size``
    consecutive values of a row, scales row-major ``(tokens, hidden //
    group_size)``."""

    group_size: int
    quant_dtype: torch.dtype
    scale_dtype: torch.dtype
    # the preshuffled GEMM operand layout instead of row-major: values
    # ``shuffle_weight(layout=(16, 16))`` of the rows padded to 16, scales
    # ``shuffle_scale_a16w4`` of the rows padded to 32 (``quant_shape`` /
    # ``scale_shape``; the padding rows are not written)
    shuffled: bool = False


# The group quants, by route: those routed through
# CudaCommunicator.fused_allreduce_rmsnorm_group_quant.
GROUP_QUANTS = {
    # OCP MXFP8: E4M3 values, one E8M0 scale per 32 (per_1x32_mx_quant_hip's).
    "mxfp8": GroupQuant(32, fp8, fp8_e8m0),
    # the same bytes as the preshuffled GEMM operand (``shuffle=True``)
    "mxfp8_shuffled": GroupQuant(32, fp8, fp8_e8m0, shuffled=True),
}
# route -> its preshuffled-operand route (``shuffle=True``)
SHUFFLED_ROUTES = {"mxfp8": "mxfp8_shuffled"}


def shuffled_route(route: str) -> str:
    """The route of ``route`` with ``shuffle=True`` (MXFP8 only)."""
    shuffled = SHUFFLED_ROUTES.get(route)
    if shuffled is None:
        raise ValueError(f"shuffle=True is MXFP8-only, got {route}")
    return shuffled


# Lookup sets for trace-safe dispatch: `enum == enum` graph-breaks Dynamo, so
# match on int `.value` / string membership instead.
_PER_GROUP_QUANT_ALIASES = frozenset(
    name for name, route in QUANT_ALIASES.items() if route == "per_group"
)
_PER_GROUP_QUANT_VALUES = frozenset(
    q.value
    for q in (
        getattr(QuantType, "per_1x128", None),
        getattr(QuantType, "per_128x128", None),
    )
    if q is not None
)
_PER_TOKEN_QUANT_VALUES = frozenset(
    q.value for q in (getattr(QuantType, "per_Token", None),) if q is not None
)
_PER_1X32_QUANT_VALUES = frozenset(
    q.value for q in (getattr(QuantType, "per_1x32", None),) if q is not None
)


def is_per_group_quant(quant_type) -> bool:
    if isinstance(quant_type, str):
        return quant_type.lower() in _PER_GROUP_QUANT_ALIASES
    return getattr(quant_type, "value", quant_type) in _PER_GROUP_QUANT_VALUES


def _granularity(quant_type):
    """(granularity, the element type its name fixes or None); granularity None
    for a quant_type the fused op does not take."""
    if isinstance(quant_type, str):
        name = quant_type.lower()
        fmt = FORMAT_ALIASES.get(name)
        if fmt is not None:
            return fmt
        return GRANULARITY_ALIASES.get(name), None
    v = getattr(quant_type, "value", quant_type)
    if v in _PER_GROUP_QUANT_VALUES:
        return "per_1x128", None
    if v in _PER_TOKEN_QUANT_VALUES:
        return "per_token", None
    if v in _PER_1X32_QUANT_VALUES:
        return "per_1x32", None
    return None, None


def canonical_quant_type(quant_type, quant_dtype=None) -> str:
    """Trace-safe route key ("per_token" / "per_group" / "mxfp4" / "mxfp8") of a
    (quant_type, quant_dtype) pair.

    quant_type is a granularity (a QuantType or its name) or a format name;
    quant_dtype picks the element type, and None keeps the one the format names
    or the granularity meant before quant_dtype (FP4 for per_1x32, else FP8).
    Reduces the pybind enum via int ``.value`` (never ``enum == enum``, which
    graph-breaks Dynamo) so downstream string guards match under torch.compile.
    """
    granularity, named_dtype = _granularity(quant_type)
    if granularity is None:
        raise ValueError(
            "unsupported fused AR+RMSNorm quant_type="
            f"{quant_type!r}; expected per_token, per_group/per_1x128, per_1x32, "
            "mxfp4 or mxfp8"
        )
    if quant_dtype is None:
        quant_dtype = DEFAULT_DTYPE[granularity] if named_dtype is None else named_dtype
    elif named_dtype is not None and quant_dtype != named_dtype:
        raise ValueError(
            f"quant_type={quant_type!r} names {named_dtype}, "
            f"not quant_dtype={quant_dtype}"
        )
    route = QUANTS.get((granularity, quant_dtype))
    if route is None:
        supported = ", ".join(f"{g} {d}" for g, d in QUANTS)
        raise ValueError(
            f"unsupported fused AR+RMSNorm quant {granularity} {quant_dtype}; "
            f"supported: {supported}"
        )
    return route


def _pad(rows: int, to: int) -> int:
    return -(-rows // to) * to


def quant_shape(quant: GroupQuant, shape) -> tuple:
    """The values of an input of 2-D ``shape`` (shuffled: rows padded to 16)."""
    if quant.shuffled:
        return (_pad(shape[0], 16), shape[1])
    return tuple(shape)


def scale_shape(quant: GroupQuant, shape) -> tuple:
    """The scales of an output of ``shape``: one per group of the last dim
    (shuffled: rows padded to 32)."""
    if quant.shuffled:
        return (_pad(shape[0], 32), shape[1] // quant.group_size)
    return tuple(shape[:-1]) + (shape[-1] // quant.group_size,)


def check_input(name: str, quant: GroupQuant, x: torch.Tensor) -> None:
    if x.dim() != 2 or x.shape[-1] % quant.group_size:
        raise ValueError(
            f"{name} takes a 2-D input with hidden divisible by {quant.group_size}"
        )
    if quant.shuffled and x.shape[-1] % (8 * quant.group_size):
        # shuffle_scale_a16w4 tiles the scale columns by 8 (256 values)
        raise ValueError(
            f"{name} with shuffle=True takes hidden divisible by {8 * quant.group_size}"
        )
