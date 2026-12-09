# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Warm a FlyDSL op up by replaying the call its caller really makes.

The public entries that pick and launch FlyDSL kernels (the fused-MoE
entries, the GEMMs, ``MegaMoEV2``; :data:`ENTRIES`) are wrapped by
:func:`replayed_entry`. The first call of a process with a given *call
signature* builds, before it launches anything, the AOT entries that call
can launch at any token count, and later calls with that signature go
straight on::

    signature = every argument of the call, the token count M left out
              + the device (arch, CU count, name) and the EP world size

No list picks the arguments: the whole bound call (defaults applied) is
abstracted value by value (:func:`spec_of`). A tensor is its shape, with the
token dimension blanked where the entry declares one (``tokens``: M rows, or
M rounded up to whole blocks of rows; ``flat``: M in all dimensions but the
last), its dtype, its layout (strides, dense dimensions recomputed for
another M), the alignment of its address, its Python attributes
(``is_shuffled``, ...) and whether it is there at all; a scalar, string,
enum, dtype, tuple, dict or dataclass is its value. An argument added to an
entry later is in the signature without anything here changing. Values that
are no property of the call (``data_ptr``, a caller's hook an entry has a
stand-in for) are left out, so that the signature is stable from call to
call.

The warm-up (:func:`warm_up_call`) writes the signature to a file in the AOT
cache directory and has ``aiter.aot.flydsl.call_replay`` replay it, in a
process of its own that it keeps for the next signature (:func:`_serve`).
That replay calls the same function on FakeTensors under ``COMPILE_ONLY``,
at every token count the runtime may tell apart (from 0 to
``AITER_FLYDSL_AOT_WARM_UP_MAX_M``), and builds the entries those calls
request. Its stamp is made of the signature, the tuned tables the entry
reads, the toolchain, the aiter sources and the variables they name
(``aot_warm_up._stamp``): another process with the same call finds it and
replays nothing.

A call is settled when its signature is, or when the replay of a settled
signature made that very call (:func:`covers`). Every launch passes the
wrapper, so a settled call is told by its arguments as they were passed,
without making its signature again (:func:`_fits`).

``AITER_FLYDSL_AOT_STRICT=1``: a FlyDSL kernel that is still built (an AOT
miss), traced or compiled (the JIT path) while such an entry runs, after
its warm-up, raises :class:`StrictCompileError`, naming the kernel and the
call signature. For validation; off by default.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import enum
import functools
import hashlib
import importlib
import inspect
import json
import logging
import math
import operator
import os
import pickle
import select
import subprocess
import threading
import weakref
from pathlib import Path

logger = logging.getLogger("aiter")

STRICT_ENV = "AITER_FLYDSL_AOT_STRICT"
MAX_M_ENV = "AITER_FLYDSL_AOT_WARM_UP_MAX_M"
_DEFAULT_MAX_M = 8 * 131072
REPLAY_MODULE = "aiter.aot.flydsl.call_replay"

_TRUE = ("1", "true", "yes", "on")
_FALSE = ("0", "false", "no", "off")


def env_flag(name: str, default: bool) -> bool:
    """A switch: ``1``/``true``/``yes``/``on`` and ``0``/``false``/``no``/
    ``off`` (any case); unset, empty or anything else is ``default``."""
    value = os.environ.get(name, "").strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    return default


def strict() -> bool:
    return env_flag(STRICT_ENV, False)


def max_m() -> int:
    """The largest token count a call is replayed at
    (``AITER_FLYDSL_AOT_WARM_UP_MAX_M``)."""
    try:
        return max(1, int(os.environ[MAX_M_ENV]))
    except (KeyError, ValueError):
        return _DEFAULT_MAX_M


@dataclasses.dataclass(frozen=True)
class Entry:
    """A public entry whose calls are replayed.

    ``target``: ``module:qualname`` of the function (or class, for
    ``kind="instance"``) the replay calls: for a function, the one
    :func:`replayed_entry` wraps in that module, which may sit beneath the
    public name's own decorators. ``tokens``: the arguments whose dimension
    0 is the token count M, the first of them the one M is read from (the
    others may be padded: :func:`_token_dim`); those also in ``flat`` have
    the tokens in all their dimensions but the last (``[..., K]``
    activations a GEMM flattens). ``maybe_tokens``: those that have a token
    dimension when they have M rows (an activation scale per token, or a
    per-tensor one). ``normalize``: arguments the replay replaces by a
    value that builds the same kernels (a MegaMoE instance's rank: the
    kernels take the rank at launch). ``tables``: the tuned tables the
    entry's host code reads, whose contents the stamp holds and whose tuned
    token counts the replay starts from: ``module:function`` naming them, or
    the names of their paths in ``AITER_CONFIGS``. ``prepare``:
    ``module:function(arch, cu_num)`` a replay calls once before it names
    anything (a C++ helper its workers would each build). ``tiles``: its
    kernels follow M's tile counts (a GEMM's: ``call_replay._TILE``), so a
    replay names every tile edge. ``archs``: the archs with a replay (empty: every arch).
    ``stand_ins``: (argument, ``module:function``) pairs: a hook of the
    caller's (a closure no replay can remake) that the replay passes that
    function for, where the call sets it. ``opaque_when_set``: arguments
    that, when set, make the call one no replay remakes (the EP scatter context: an arena address and this step's
    shape), so it is not warmed up and its launches build what they miss."""

    target: str
    kind: str = "call"
    tokens: tuple = ()
    flat: tuple = ()
    maybe_tokens: tuple = ()
    normalize: tuple = ()
    tables: str | tuple | None = None
    prepare: str | None = None
    tiles: bool = False
    archs: tuple = ()
    switch: str = "AITER_FLYDSL_AOT_WARM_UP_SHAPES"
    stand_ins: tuple = ()
    opaque_when_set: tuple = ()


def ordinary_stage2(*, ordinary_stage2, stage2_args, stage2_kwargs):
    """What a replay passes for a caller's ``_stage2_override``: it launches
    the stage 2 the runtime picked, which such a caller launches later
    itself (``fused_moe_run_stage2``) or replaces by kernels of its own (a
    fused collective's, which its own first launch builds)."""
    return ordinary_stage2(*stage2_args, **stage2_kwargs)


def _moe(target: str, **more) -> Entry:
    return Entry(
        target,
        tokens=("hidden_states", "topk_weight", "topk_ids", "gating_output"),
        maybe_tokens=("output", "a1_scale", "a2_scale"),
        tables="aiter.aot.flydsl.moe:default_csvs",
        prepare="aiter.aot.flydsl.moe:_load_host_helpers",
        stand_ins=(("_stage2_override", f"{__name__}:ordinary_stage2"),),
        opaque_when_set=("stage2_scatter",),
        **more,
    )


def _gemm(target: str, *tables: str, tokens=("XQ", "x_scale", "out"), **more) -> Entry:
    """A GEMM entry: its activations, their scale (a row a token, padded by
    some callers) and the output a caller owns have M rows."""
    return Entry(
        target,
        tokens=tokens,
        tables=tuple(f"AITER_CONFIG_{table}_FILE" for table in tables),
        tiles=True,
        **more,
    )


_A8W8 = "aiter.ops.gemm_op_a8w8"
_BATCHED = "aiter.ops.batched_gemm_op_a8w8"
# The e8m0 block-scale table, and the batched one an entry reads where it
# runs the batched kernel at one group.
_MXSCALE = (
    "GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE",
    "BATCHED_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE",
)

ENTRIES = {
    "fused_moe": _moe("aiter.fused_moe:fused_moe"),
    "fused_moe_impl": _moe("aiter.fused_moe:_fused_moe_impl"),
    "moev2_fused_moe": _moe("aiter.moev2.api:fused_moe"),
    "fused_moe_router": _moe("aiter.fused_moe:fused_moe_router"),
    # The GEMMs, each wrapped where its public spellings meet (beneath the
    # routed custom op, whose fake would answer a replay in its place).
    "gemm_a8w8_bpreshuffle": _gemm(
        f"{_A8W8}:_gemm_a8w8_bpreshuffle_into",
        "GEMM_A8W8_BPRESHUFFLE",
        tokens=("XQ", "x_scale", "Y"),
    ),
    "gemm_a8w8_bpreshuffle_splitk_deferred": _gemm(
        f"{_A8W8}:gemm_a8w8_bpreshuffle_splitk_deferred", "GEMM_A8W8_BPRESHUFFLE"
    ),
    "gemm_a8w8_blockscale": _gemm(
        f"{_A8W8}:_gemm_a8w8_blockscale_native",
        "GEMM_A8W8",
        "GEMM_A8W8_BLOCKSCALE",
        "GEMM_A8W8_BLOCKSCALE_GROUP32",
        "GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE",
        *_MXSCALE,
    ),
    "gemm_a8w8_blockscale_bpreshuffle": _gemm(
        f"{_A8W8}:_gemm_a8w8_blockscale_bpreshuffle_native",
        "GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE",
        *_MXSCALE,
    ),
    # An odd M arrives with XQ padded by a row: M is the x_scale's.
    "gemm_a8w8_blockscale_abpreshuffle": _gemm(
        f"{_A8W8}:gemm_a8w8_blockscale_abpreshuffle",
        "GEMM_A8W8_BLOCKSCALE_ABPRESHUFFLE",
        *_MXSCALE,
        tokens=("x_scale", "XQ", "out"),
    ),
    "gemm_a8w8_mxfp8_bpreshuffle": _gemm(
        f"{_A8W8}:gemm_a8w8_mxfp8_bpreshuffle",
        "GEMM_A8W8_MXFP8_BPRESHUFFLE",
        _MXSCALE[1],
    ),
    "batched_gemm_a8w8_mxscale_bpreshuffle": _gemm(
        f"{_BATCHED}:_batched_gemm_a8w8_mxscale_bpreshuffle_impl",
        _MXSCALE[1],
        tokens=("x", "x_scale"),
    ),
    "batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant": _gemm(
        f"{_BATCHED}:batched_gemm_a8w8_mxscale_bpreshuffle_fused_quant",
        _MXSCALE[1],
        tokens=("x", "x_scale"),
    ),
    "gemm_a16w16": _gemm(
        "aiter.tuned_gemm:_gemm_a16w16",
        "GEMM_BF16",
        tokens=("A", "out"),
        flat=("A", "out"),
    ),
    "gemm_a4w4": _gemm(
        "aiter.ops.gemm_op_a4w4:gemm_a4w4",
        "GEMM_A4W4",
        "GEMM_A4W4_MXSCALE_BPRESHUFFLE",
        tokens=("A", "A_scale"),
        flat=("A",),
    ),
    "mega_moe_v2": Entry(
        "aiter.ops.flydsl.kernels.mega_moe.mega_moe_v2:MegaMoEV2",
        kind="instance",
        normalize=(("rank", 0), ("device", None)),
        tables="aiter.aot.flydsl.call_replay:mega_moe_tables",
        archs=("gfx950",),
        switch="AITER_FLYDSL_AOT_WARM_UP",
    ),
}


# --- The signature of a call ---------------------------------------------


class Unreplayable(Exception):
    """A value the replay cannot remake (a process group, a closure)."""


@dataclasses.dataclass(frozen=True)
class TensorSpec:
    """A tensor of a call, without its data. ``shape`` has None at the token
    dimension ``token_dim``, whose size is M rounded up to a multiple of
    ``token_pad`` (a scale padded to whole blocks of rows); ``strides`` has
    None where the dimension is dense (its stride follows from the sizes
    inside it), else the stride. ``align`` is the largest power of two (up
    to 16) dividing its address; ``attrs`` its Python attributes."""

    shape: tuple
    strides: tuple
    order: tuple
    dtype: object
    device: str
    token_dim: int | None
    align: int
    attrs: tuple = ()
    requires_grad: bool = False
    token_pad: int = 1
    # How many leading dimensions of the tensor the token dimension stands
    # for (``Entry.flat``): ``shape`` is that of the tensor flattened.
    lead: int = 1

    def __repr__(self) -> str:
        m = "M" if self.token_pad == 1 else f"M^{self.token_pad}"
        if self.lead > 1:
            m = f"{m}:{self.lead}d"
        shape = ",".join(m if s is None else str(s) for s in self.shape)
        strides = ",".join("*" if s is None else str(s) for s in self.strides)
        extra = f" {dict(self.attrs)}" if self.attrs else ""
        return (
            f"Tensor[{shape}]({self.dtype}, strides={strides}, "
            f"align={self.align}{extra})"
        )


@dataclasses.dataclass(frozen=True)
class EnumSpec:
    cls: object
    value: object

    def __repr__(self) -> str:
        return f"{getattr(self.cls, '__name__', self.cls)}.{self.value}"


@dataclasses.dataclass(frozen=True)
class ObjectSpec:
    """A dataclass (``fields``), or an object pickled by reference."""

    cls: object
    fields: tuple = ()
    pickled: bytes | None = None

    def __repr__(self) -> str:
        if self.pickled is not None:
            return f"<{getattr(self.cls, '__qualname__', self.cls)}>"
        inner = ", ".join(f"{k}={v!r}" for k, v in self.fields)
        return f"{getattr(self.cls, '__qualname__', self.cls)}({inner})"


@dataclasses.dataclass(frozen=True)
class Opaque:
    """A value no replay can remake: the signature names its type only."""

    type_name: str


@dataclasses.dataclass(frozen=True)
class StandIn:
    """A hook of the caller's that is set (``Entry.stand_ins``): the replay
    passes ``target`` for it."""

    target: str


_NAN = ("nan",)
_PLAIN = (str, bytes, type(None))


def _flat(shape) -> tuple:
    """``shape`` with all its dimensions but the last as one."""
    return (math.prod(shape[:-1]), shape[-1])


# The row blocks callers pad a token argument to, tried first: a row for an
# odd M, the 32 rows of an MX scale block, the 256 of a tile.
_PADS = (2, 32, 256)


def _token_dim(shape, m: int, must: bool) -> tuple:
    """(token dimension, padding) of an argument the entry names. A
    ``tokens`` argument (``must``) has M rows, or M rounded up to a multiple
    of a power of two: one of ``_PADS``, else the smallest that fits (one
    call does not tell which; a later call the guess does not fit is another
    signature, whose replay makes both). A ``maybe_tokens`` one with two or
    more dimensions has the token dimension when it has M rows. (None, 1):
    no token dimension."""
    if not len(shape):
        return None, 1
    if shape[0] == m:
        return (0, 1) if must or len(shape) > 1 else (None, 1)
    if must:
        pads, pad = list(_PADS), 4
        while pad < 2 * shape[0]:
            pads.append(pad)
            pad *= 2
        for pad in pads:
            if -(-m // pad) * pad == shape[0]:
                return 0, pad
    return None, 1


# The alignment of an address the signature tells apart, up to that of the
# widest vector load (16 bytes): a view at another offset of its storage may
# take another kernel. Coarser alignment would tell fresh allocations apart
# (the CPU allocator's are 64-byte aligned, the caching allocator's 512).
_ALIGN = 16

# What a FakeTensor (a replay's tensor, a test's) holds in its ``__dict__``.
_FAKE_TENSOR_ATTRS = frozenset(
    {"fake_mode", "fake_device", "constant", "real_tensor", "pytype", "dispatch_keys"}
)


def _attrs(extra: dict):
    """The caller's own attributes of a tensor (``is_shuffled``, a layout
    tag) among those of its ``__dict__``: not torch's private ones, those a
    FakeTensor carries itself, or a callable (vLLM's ``weight_loader``)."""
    return (
        (k, v)
        for k, v in extra.items()
        if not k.startswith("_") and k not in _FAKE_TENSOR_ATTRS and not callable(v)
    )


def _tensor_spec(tensor, token=None) -> TensorSpec:
    token_dim, token_pad, lead = token or (None, 1, 1)
    shape, stride = tuple(tensor.shape), tensor.stride()
    if lead > 1:
        shape, stride = _flat(shape), (shape[-1], 1)
    try:
        address = tensor.data_ptr()
    except Exception:  # noqa: BLE001  a meta tensor, a tensor of no storage
        address = 0
    align = _ALIGN if not address else min(_ALIGN, address & -address)
    attrs = ()
    extra = getattr(tensor, "__dict__", None)
    if extra:
        # A value no replay can remake is no layout tag the host code
        # reads: left out.
        attrs = tuple(
            sorted(
                (k, spec)
                for k, spec in ((k, spec_of(v)) for k, v in _attrs(extra))
                if _replayable(spec)
            )
        )
    return _tensor_spec_of(
        shape,
        stride,
        tensor.dtype,
        tensor.device.type,
        token_dim,
        align,
        attrs,
        tensor.requires_grad,
        token_pad,
        lead,
    )


@functools.lru_cache(maxsize=4096)
def _tensor_spec_of(
    shape,
    stride,
    dtype,
    device,
    token_dim,
    align,
    attrs,
    requires_grad,
    token_pad,
    lead,
) -> TensorSpec:
    """The spec of a tensor of these properties: made once (each launch of
    an entry asks for the specs of its tensors)."""
    # Innermost first: a dimension is dense if its stride is the extent of
    # those inside it, which then holds for any size of the token dimension.
    # A dimension of size 1 has no stride of its own (a tensor of one token
    # is any layout of it): it is taken outermost.
    order = sorted(
        range(len(shape)),
        key=lambda d: (shape[d] == 1, stride[d], shape[d], -d),
    )
    strides = [None] * len(shape)
    extent = 1
    for d in order:
        if shape[d] == 1:
            strides[d] = None
            continue
        strides[d] = None if stride[d] == extent else stride[d]
        extent = stride[d] * shape[d]
    if token_dim is not None:
        shape = shape[:token_dim] + (None,) + shape[token_dim + 1 :]
    return TensorSpec(
        shape,
        tuple(strides),
        tuple(order),
        dtype,
        device,
        token_dim,
        align,
        attrs,
        bool(requires_grad),
        token_pad,
        lead,
    )


def _same(value, token):
    return value


def _float_spec(value, token):
    return _NAN if math.isnan(value) else ("float", value)


def _torch_spec(value, token):
    return ("torch", str(value))


# The spec of a value by its exact type, for the types an entry call passes
# most (each launch of an entry asks for the spec of every argument);
# :func:`_spec_of` adds a tensor or an enum type when it meets one.
_BY_TYPE = {
    type(None): _same,
    str: _same,
    bytes: _same,
    bool: _same,
    int: lambda value, token: ("int", value),
    float: _float_spec,
}


def spec_of(value, token=None):
    """``value`` as the signature holds it: hashable, picklable data from
    which the replay remakes an equivalent value (:func:`remake`). ``token``
    is a tensor's (token dimension, padding), where it has one."""
    by_type = _BY_TYPE.get(type(value))
    if by_type is not None:
        return by_type(value, token)
    return _spec_of(value, token)


def _spec_of(value, token):
    import torch

    cls = type(value)
    if isinstance(value, torch.Tensor):
        if cls is torch.Tensor or cls is torch.nn.Parameter:
            _BY_TYPE[cls] = _tensor_spec
        return _tensor_spec(value, token)
    if cls is torch.dtype or cls is torch.device:
        _BY_TYPE[cls] = _torch_spec
    if isinstance(value, _PLAIN):
        return value
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and not isinstance(value, enum.Enum):
        return ("int", int(value))
    if isinstance(value, float):
        return _NAN if math.isnan(value) else ("float", value)
    if isinstance(value, (torch.dtype, torch.device)):
        return ("torch", str(value))
    if type(value).__module__ == "numpy" and hasattr(value, "item") and not value.shape:
        return spec_of(value.item())  # a numpy scalar: its value
    if isinstance(value, enum.Enum):
        _BY_TYPE[cls] = lambda value, token: EnumSpec(type(value), value.name)
        return EnumSpec(cls, value.name)
    if hasattr(cls, "__members__") and hasattr(value, "value"):
        # A pybind11 enum (ActivationType, QuantType, ...).
        _BY_TYPE[cls] = lambda value, token: EnumSpec(type(value), int(value.value))
        return EnumSpec(cls, int(value.value))
    if isinstance(value, tuple) and not hasattr(value, "_fields"):
        return ("tuple", tuple(spec_of(v) for v in value))
    if isinstance(value, list):
        return ("list", tuple(spec_of(v) for v in value))
    if isinstance(value, (set, frozenset)):
        return ("set", tuple(sorted((spec_of(v) for v in value), key=repr)))
    if isinstance(value, dict):
        return ("dict", tuple(sorted((k, spec_of(v)) for k, v in value.items())))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = tuple(
            (f.name, spec_of(getattr(value, f.name))) for f in dataclasses.fields(value)
        )
        return ObjectSpec(cls, fields)
    if hasattr(value, "_fields"):  # a namedtuple
        return ObjectSpec(
            cls, tuple((k, spec_of(v)) for k, v in zip(value._fields, value))
        )
    if (
        isinstance(value, functools.partial)
        or inspect.isroutine(value)
        or (isinstance(value, type))
    ):
        # A module-level function or class pickles by its name; a closure,
        # a lambda or a bound method of a live object does not.
        try:
            return ObjectSpec(
                (
                    "callable",
                    getattr(value, "__module__", ""),
                    getattr(value, "__qualname__", repr(type(value))),
                ),
                pickled=pickle.dumps(value, protocol=4),
            )
        except Exception:  # noqa: BLE001
            return Opaque(
                f"{getattr(value, '__module__', '')}.{getattr(value, '__qualname__', cls.__qualname__)}"
            )
    return Opaque(f"{cls.__module__}.{cls.__qualname__}")


def _replayable(spec) -> bool:
    if isinstance(spec, Opaque):
        return False
    if isinstance(spec, TensorSpec):
        return all(_replayable(v) for _, v in spec.attrs)
    if isinstance(spec, ObjectSpec):
        return all(_replayable(v) for _, v in spec.fields)
    if isinstance(spec, tuple):
        return all(_replayable(v) for v in spec)
    return True


@dataclasses.dataclass(frozen=True)
class CallSignature:
    """What a warm-up replays: the entry and its bound arguments
    (:func:`spec_of`), the token count of the call that was captured (the
    replay starts there), and the device."""

    entry: str
    args: tuple
    m: int | None
    device: tuple

    def key(self) -> tuple:
        return (self.entry, self.args, self.device)

    def digest(self) -> str:
        # Every field of every spec (their reprs are short, for logs).
        return hashlib.sha256(repr(_canonical(self.key())).encode()).hexdigest()[:24]

    def describe(self) -> str:
        args = ", ".join(f"{name}={value!r}" for name, value in self.args)
        device = ", ".join(f"{k}={v}" for k, v in self.device)
        return f"{self.entry}({args}) [M={self.m}; {device}]"


def _canonical(value):
    """``value`` with every spec written out field by field, and a class by
    its name: what a stamp's digest is made of."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return (
            type(value).__name__,
            tuple(
                (f.name, _canonical(getattr(value, f.name)))
                for f in dataclasses.fields(value)
            ),
        )
    if isinstance(value, tuple):
        return tuple(_canonical(v) for v in value)
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    return value


class _Binder:
    """Binds a call to every parameter of the entry, defaults applied, by
    name: fast enough for every launch (``inspect.Signature.bind`` is not)."""

    def __init__(self, fn, skip_self: bool):
        sig = inspect.signature(fn)
        params = list(sig.parameters.values())
        if skip_self:
            params = params[1:]
        self.names = tuple(p.name for p in params)
        self.positional = tuple(
            p.name
            for p in params
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        )
        self.defaults = {p.name: p.default for p in params if p.default is not p.empty}

    def bind(self, args, kwargs) -> dict:
        """Every parameter by name, in the entry's order however the call
        spells them; then the keywords of ``**kwargs``, by name."""
        if len(args) > len(self.positional):
            raise Unreplayable("positional arguments past the named ones")
        given = {**self.defaults, **dict(zip(self.positional, args)), **kwargs}
        bound = {name: given.pop(name) for name in self.names if name in given}
        bound.update(sorted(given.items()))
        return bound


def capture(name: str, entry: Entry, bound: dict) -> CallSignature:
    """The signature of a call of ``entry`` with arguments ``bound``."""
    import torch

    tokens, maybe, flat = entry.tokens, entry.maybe_tokens, entry.flat
    m = None
    for arg in tokens:
        value = bound.get(arg)
        if isinstance(value, torch.Tensor) and value.dim():
            shape = value.shape
            m = int(
                math.prod(shape[:-1]) if arg in flat and len(shape) > 2 else shape[0]
            )
            break
    special = _special_args(entry)
    defaults = _default_specs.get(name)
    if defaults is None:
        defaults = _default_specs[name] = {}
    args = []
    for arg, value in bound.items():
        if arg not in special:
            # An argument left to its default (most of them) is the default's
            # spec, made once.
            known = defaults.get(arg)
            if known is not None and known[0] is value:
                args.append((arg, known[1]))
                continue
        else:
            if arg in entry.opaque_when_set and _is_set(value):
                args.append((arg, Opaque(f"{arg} (set)")))
                continue
            if arg in dict(entry.stand_ins) and value is not None:
                args.append((arg, StandIn(dict(entry.stand_ins)[arg])))
                continue
            if arg in dict(entry.normalize):
                value = dict(entry.normalize)[arg]
        token = None
        if m is not None and isinstance(value, torch.Tensor):
            if arg in tokens or arg in maybe:
                shape, lead = value.shape, 1
                if arg in flat and len(shape) > 2 and value.is_contiguous():
                    shape, lead = _flat(shape), len(shape) - 1
                token = (*_token_dim(shape, m, arg in tokens), lead)
                if token[0] is None:
                    token = None
        spec = spec_of(value, token)
        if arg not in special and (
            type(value) in _IMMUTABLE or isinstance(spec, EnumSpec)
        ):
            defaults[arg] = (value, spec)
        args.append((arg, spec))
    return CallSignature(name, tuple(args), m, _device_info())


# Per entry: an argument's last immutable value and its spec (an argument
# passed the same object as the call before, a default most often, takes the
# spec made then).
_default_specs: dict = {}
_IMMUTABLE = frozenset({type(None), bool, int, float, str, bytes})


def _is_set(value) -> bool:
    if value is None or value is False:
        return False
    return not (type(value) is int and value == 0)


@functools.lru_cache(maxsize=None)
def _special_args(entry: Entry) -> frozenset:
    return frozenset(
        (
            *entry.opaque_when_set,
            *(k for k, _ in entry.normalize),
            *(k for k, _ in entry.stand_ins),
        )
    )


@functools.cache
def _device_info_cached(index: int) -> tuple:
    import torch

    props = torch.cuda.get_device_properties(index)
    arch = getattr(props, "gcnArchName", "").split(":")[0]
    return (
        ("arch", arch),
        ("cu_num", int(props.multi_processor_count)),
        ("name", str(props.name)),
    )


def _device_info() -> tuple:
    """The device the call runs on, as the replay needs it: arch, CU count,
    name (the tuned combine table is keyed on it) and the EP world size."""
    info = []
    try:
        import torch

        if torch.cuda.is_available():
            info.extend(_device_info_cached(torch.cuda.current_device()))
    except Exception:  # noqa: BLE001  no device: the warm-up is skipped
        pass
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            info.append(("world_size", int(dist.get_world_size())))
    except Exception:  # noqa: BLE001
        pass
    return tuple(info)


# --- Remaking a call from its signature (the replay) ---------------------


def _layout(spec: TensorSpec, m: int | None) -> tuple:
    """(shape, strides) of the tensor of ``spec`` in a call of M = ``m``."""
    shape = list(spec.shape)
    if spec.token_dim is not None:
        shape[spec.token_dim] = -(-m // spec.token_pad) * spec.token_pad
    # The dense dimensions take the extent of those inside them, innermost
    # first as they were captured; the others keep their stride.
    stride = [0] * len(shape)
    extent = 1
    for d in spec.order:
        stride[d] = extent if spec.strides[d] is None else spec.strides[d]
        extent = stride[d] * shape[d]
    return tuple(shape), tuple(stride)


def _same_tensor(known: TensorSpec, spec: TensorSpec, m: int) -> bool:
    """Whether the tensor of ``spec`` in a call of M = ``m`` is the one a
    replay of ``known`` makes at that M."""
    if known == spec:
        return True
    blank = dict(shape=(), strides=(), order=(), token_dim=None, token_pad=1)
    return dataclasses.replace(known, **blank) == dataclasses.replace(
        spec, **blank
    ) and _layout(known, m) == _layout(spec, m)


def covers(known: "CallSignature", signature: "CallSignature") -> bool:
    """Whether the call ``signature`` was made of is one the replay of
    ``known`` makes: the same entry, device and arguments, each tensor as
    that replay lays it out at this M. (Two signatures of one caller differ
    where a call leaves open what follows M: an activation scale of as many
    rows as there are experts, at M experts; rows padded to 32, at M = 32.)"""
    if (known.entry, known.device) != (signature.entry, signature.device):
        return False
    if signature.m is None or len(known.args) != len(signature.args):
        return known.args == signature.args
    for (name, a), (other, b) in zip(known.args, signature.args):
        if name != other:
            return False
        if isinstance(a, TensorSpec) and isinstance(b, TensorSpec):
            if not _same_tensor(a, b, signature.m):
                return False
        elif a != b:
            return False
    return True


def _rebuild_tensor(spec: TensorSpec, m: int | None):
    import torch

    shape, stride = _layout(spec, m)
    element = torch.empty((), dtype=spec.dtype).element_size()
    # An address of the same alignment (a storage starts page-aligned).
    offset = 0
    if spec.align < _ALIGN and spec.align % element == 0:
        offset = spec.align // element
    size = 0
    if all(s > 0 for s in shape):
        size = 1 + sum((s - 1) * st for s, st in zip(shape, stride))
    storage = torch.empty(offset + size, dtype=spec.dtype, device=spec.device)
    tensor = storage.as_strided(shape, stride, offset)
    if spec.lead > 1:
        tensor = tensor.view(shape[0], *(1,) * (spec.lead - 1), shape[1])
    for key, value in spec.attrs:
        setattr(tensor, key, remake(value, m))
    if spec.requires_grad and tensor.dtype.is_floating_point:
        tensor.requires_grad_(True)
    return tensor


def remake(spec, m: int | None = None):
    """The value a signature item stands for (FakeTensors under a dry run)."""
    if isinstance(spec, TensorSpec):
        return _rebuild_tensor(spec, m)
    return _remake_value(spec, m)


def _remake_value(spec, m=None):
    import torch

    if isinstance(spec, (str, bytes, bool, type(None))):
        return spec
    if spec == _NAN:
        return math.nan
    if isinstance(spec, StandIn):
        return resolve(spec.target)
    if isinstance(spec, EnumSpec):
        if isinstance(spec.cls, type) and issubclass(spec.cls, enum.Enum):
            return spec.cls[spec.value]
        return spec.cls(spec.value)
    if isinstance(spec, ObjectSpec):
        if spec.pickled is not None:
            return pickle.loads(spec.pickled)
        if hasattr(spec.cls, "_fields"):
            return spec.cls(**{k: remake(v, m) for k, v in spec.fields})
        obj = spec.cls.__new__(spec.cls)
        for k, v in spec.fields:
            object.__setattr__(obj, k, remake(v, m))
        return obj
    if isinstance(spec, Opaque):
        raise Unreplayable(spec.type_name)
    tag, value = spec
    if tag == "int":
        return int(value)
    if tag == "float":
        return float(value)
    if tag == "torch":
        if value.startswith("torch."):
            return getattr(torch, value.split(".", 1)[1])
        return torch.device(value)
    if tag == "tuple":
        return tuple(remake(v, m) for v in value)
    if tag == "list":
        return [remake(v, m) for v in value]
    if tag == "set":
        return {remake(v, m) for v in value}
    if tag == "dict":
        return {k: remake(v, m) for k, v in value}
    raise ValueError(f"no value for {spec!r}")


def resolve(target: str):
    module, _, qualname = target.partition(":")
    obj = importlib.import_module(module)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


def target_of(name: str):
    """What a replay of the entry ``name`` calls: the function
    :func:`replayed_entry` wrapped (its module imported, which wraps it),
    not whatever the public name is bound to above it (a routed custom op,
    whose fake answers FakeTensors); an instance entry's class."""
    entry = ENTRIES[name]
    if entry.kind == "instance":
        return resolve(entry.target)
    importlib.import_module(entry.target.partition(":")[0])
    return _wrapped[name]


def remake_call(signature: CallSignature, m: int | None) -> dict:
    """The keyword arguments of a call of the signature at M = ``m``."""
    return {name: remake(spec, m) for name, spec in signature.args}


# --- The warm-up ---------------------------------------------------------

# Signatures (``CallSignature.key()``) whose warm-up is settled in this
# process, and what it came to; and those a warm-up was run for, with what
# it came to (the others are calls one of these covers).
_settled: dict = {}
_replayed: list = []
# The function each entry's wrapper wraps, by entry name (``target_of``).
_wrapped: dict = {}
# The entry call this thread is inside of: inner entries are part of it.
_local = threading.local()
# The signature of the entry call under way, for StrictCompileError.
_current: contextvars.ContextVar = contextvars.ContextVar(
    "flydsl_call_signature", default=None
)
# What strict mode found, also where the error raised was caught on the way.
_violations: list = []
_reported_unreplayable: set = set()


class StrictCompileError(AssertionError):
    """A FlyDSL kernel was built at a launch inside a warmed-up entry call
    (``AITER_FLYDSL_AOT_STRICT=1``)."""


def violations() -> list:
    """The launches strict mode refused so far: (kernel, signature) pairs."""
    return list(_violations)


def check_launch(kernel: str, what: str) -> None:
    """Called where a launch is about to build (or trace, or compile) a
    kernel: under ``AITER_FLYDSL_AOT_STRICT=1`` inside an entry call, raise."""
    signature = _current.get()
    if signature is None or not strict():
        return
    _violations.append((kernel, signature))
    raise StrictCompileError(
        f"FlyDSL {what} {kernel} at a launch after the warm-up of "
        f"{signature.describe()}"
    )


def _install_compile_hook() -> None:
    """Strict mode also watches FlyDSL's own trace and compile, which
    kernels that go through no AOT cache reach: a trace at each process's
    first launch (FlyDSL's cache holds what the replay compiled, not the
    trace), a compile on a miss of FlyDSL's cache."""
    if getattr(_install_compile_hook, "done", False):
        return
    _install_compile_hook.done = True
    try:
        from flydsl.compiler import jit_function
        from flydsl.utils import env as fly_env
    except ImportError:
        return
    compiler = jit_function.MlirCompiler
    original = compiler.compile

    def compile(cls, asm, *, func_name, config):
        if not fly_env.compile.compile_only:
            check_launch(func_name, "JIT compile of")
        return original(asm, func_name=func_name, config=config)

    compiler.compile = classmethod(compile)
    trace = jit_function.JitFunction._trace

    @functools.wraps(trace)
    def traced(self, *args, **kwargs):
        if not fly_env.compile.compile_only:
            func = getattr(self, "func", None)
            check_launch(getattr(func, "__qualname__", repr(self)), "JIT trace of")
        return trace(self, *args, **kwargs)

    jit_function.JitFunction._trace = traced


def _enabled(entry: Entry) -> bool:
    from . import aot_warm_up

    if not aot_warm_up.enabled():
        return False
    return env_flag(entry.switch, True)


def warm_up_call(signature: CallSignature, on: bool = False) -> str | None:
    """Build the entries of every call of ``signature`` for the current GPU,
    once per process and signature (``on``: the caller found it switched
    on). Returns what it came to (one of ``aot_warm_up``'s outcomes);
    nothing raises."""
    from . import aot_warm_up

    entry = ENTRIES[signature.entry]
    if not (on or _enabled(entry)):
        return aot_warm_up.OFF
    known = _known(signature)
    if known is not None:
        return known[1]
    outcome = aot_warm_up._settle(
        _settled,
        signature.key(),
        signature.describe(),
        lambda: _warm_up(entry, signature),
    )
    if outcome is not None:
        _replayed.append((signature, outcome))
    return outcome


def _known(signature: CallSignature) -> tuple | None:
    """(the settled signature whose replay made the call of ``signature``,
    what its warm-up came to): its own, or one that covers it."""
    outcome = _settled.get(signature.key())
    if outcome is not None:
        return signature, outcome
    for known, outcome in _replayed:
        if covers(known, signature):
            return known, outcome
    return None


def _tables(entry: Entry) -> tuple:
    if entry.tables is None:
        return ()
    try:
        if isinstance(entry.tables, tuple):
            from aiter.jit.core import AITER_CONFIGS

            # Naming a table's path merges its per-model files, as the
            # entry's own lookup does.
            paths = [getattr(AITER_CONFIGS, name) for name in entry.tables]
        else:
            paths = resolve(entry.tables)()
    except Exception as error:  # noqa: BLE001  the lookups report their tables
        logger.debug(f"FlyDSL AOT warm-up: no tables of {entry.target}: {error}")
        return ()
    return tuple(sorted({os.path.abspath(p) for p in paths if os.path.isfile(p)}))


def spec_path(stamp: Path) -> Path:
    return stamp.with_suffix(".call")


def _warm_up(entry: Entry, signature: CallSignature) -> str | None:
    from aiter.jit.utils.build_targets import base_gfx_arch

    from . import aot_warm_up

    what = f"{signature.entry} {signature.digest()}"
    device = aot_warm_up._replay_device(what)
    if not isinstance(device, tuple):
        return device
    arch, cu = device
    if entry.archs and base_gfx_arch(arch) not in entry.archs:
        return aot_warm_up.NO_JOB
    if not all(_replayable(spec) for _, spec in signature.args):
        if signature.entry not in _reported_unreplayable:
            _reported_unreplayable.add(signature.entry)
            opaque = [n for n, s in signature.args if not _replayable(s)]
            logger.info(
                f"FlyDSL AOT warm-up of a {signature.entry} call skipped: "
                f"{', '.join(opaque)} cannot be remade by a replay; its "
                f"launches build what they miss"
            )
        return aot_warm_up.SKIPPED
    tables = _tables(entry)

    def stamp_now():
        return aot_warm_up._stamp(
            f"call:{signature.entry}",
            tables,
            [arch, f"cu_num={cu}", signature.digest(), f"max_m={max_m()}"],
            False,
        )

    stamp = stamp_now()
    stamped = aot_warm_up._stamped(stamp)
    if stamped:
        return stamped
    if not aot_warm_up._writable(stamp):
        return aot_warm_up._read_only_skipped(what, stamp, "")

    def replay() -> str:
        path = spec_path(stamp)
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        tmp.write_bytes(pickle.dumps(signature, protocol=4))
        os.replace(tmp, path)
        logger.info(f"FlyDSL AOT warm-up of {signature.describe()}")
        _tables_as_served(tables)
        outcome = aot_warm_up._replay(
            REPLAY_MODULE,
            (),
            arch,
            cu,
            stamp,
            workers=aot_warm_up._workers(),
            extra=("--spec", str(path)),
            run=_serve,
        )
        # The stamp is named after the tables as they were read here, and
        # the replay read them after that: one another aiter process wrote
        # again meanwhile (the runtime's merged tables) has no stamp.
        if outcome == aot_warm_up.WARMED_UP and stamp_now() != stamp:
            stamp.unlink(missing_ok=True)
            logger.info(f"FlyDSL AOT warm-up: a table of {what} changed while it ran")
        return outcome

    return aot_warm_up._run_once(what, stamp, replay)


# The replay process of this one, (process, command, environment, the end it
# answers on): started at the first signature and kept for the next ones. A
# replay imports torch and aiter before it names anything, some seconds
# that a process with several signatures (a model's linear layers, a test)
# would pay for each. It ends with this process, or once idle (``--serve``
# of ``call_replay``). It keeps the tuned tables it read (its workers
# inherit them), so it is started anew where one of them changed
# (``_tables_as_served``), as where this process's environment did.
_server = None
_served_tables: dict = {}
SERVER_IDLE_ENV = "AITER_FLYDSL_AOT_WARM_UP_SERVER_IDLE"


def _drop_server() -> None:
    global _server
    _server = None


os.register_at_fork(after_in_child=_drop_server)


def _stop_server() -> None:
    global _server
    if _server is not None:
        process, _, _, answers = _server
        _server = None
        process.kill()
        process.wait()
        for end in (process.stdin, answers):
            with contextlib.suppress(OSError):  # a pipe it closed already
                end.close()


def _tables_as_served(tables: tuple) -> None:
    """Stop the replay server if a table it may have read is another file
    than it was then."""
    now = {}
    for path in tables:
        # By its contents: a process that reads a merged table writes the
        # same file again.
        with contextlib.suppress(OSError), open(path, "rb") as f:
            now[path] = hashlib.sha256(f.read()).digest()
    if any(_served_tables.get(path, state) != state for path, state in now.items()):
        _stop_server()
        _served_tables.clear()
    _served_tables.update(now)


def _serve(command: list, env: dict, log: Path, timeout: float):
    """The exit status of the call replay ``command``, run by the replay
    server (started here, or again where it ended or its command or
    environment changed), its output in ``log``."""
    global _server
    at = command.index("--spec")
    spec, base = command[at + 1], command[:at] + command[at + 2 :]
    for _ in range(2):
        if (
            _server is None
            or _server[0].poll() is not None
            or _server[1:3] != (base, env)
        ):
            _stop_server()
            read, write = os.pipe()
            with open(log, "w") as out:
                process = subprocess.Popen(
                    [*base, "--serve", str(write)],
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    pass_fds=(write,),
                    text=True,
                )
            os.close(write)
            _server = (process, base, env, os.fdopen(read))
        process, _, _, answers = _server
        try:
            process.stdin.write(json.dumps({"spec": spec, "log": str(log)}) + "\n")
            process.stdin.flush()
        except OSError:
            _stop_server()  # it ended (idle) since it was looked at
            continue
        try:
            answered = select.select([answers], [], [], timeout)[0]
            answer = answers.readline().strip() if answered else None
        except BaseException:
            # Interrupted while it replays: its answer to this signature
            # must not be read for the next one.
            _stop_server()
            raise
        if answer is None:
            _stop_server()
            return f"timed out after {timeout:.0f} s"
        if answer:
            return int(answer)
        _stop_server()  # it ended before it answered: once more, anew
    return "the replay process ended"


@contextlib.contextmanager
def _inside(signature):
    token = _current.set(signature)
    try:
        yield
    finally:
        _current.reset(token)


# --- A settled call, told by its arguments as they were passed -----------
#
# Every launch of an entry passes here. A call whose signature is settled is
# told without making the signature again (some tens of microseconds, at
# every call of a small batch): by a *plan*, the arguments of a settled call
# as they were passed, each with what to hold the next call's to:
#
#   a scalar (None, bool, int, float, str, an enum, a dtype): the same value;
#   a tensor without a token dimension (a weight, a scale, a mask): the same
#     object of the same shape and dtype, or else one of the same properties
#     as the signature holds them; and the same attributes;
#   a tensor of M rows: a plain dense one (contiguous, 16-byte aligned, no
#     attribute), of the same dtype and inner shape, of the call's M rows
#     (or as many as its padding makes of them);
#   a hook the replay stands in for (``Entry.stand_ins``): one that is set.
#
# A call with anything else (a strided activation, a list, a tensor
# attribute that is no plain value) has no plan and makes its signature at
# every call.
#
# A model passes the same weights, scales and scalars at every call, and
# other activations. So the plans of an entry are filed by the identity of
# what is fixed in them (``_Way.by_identity``): a call whose fixed arguments
# are the very objects of a settled call has only its token tensors'
# shape, dtype and layout compared (``_tokens_fit``), which is what a launch
# costs here (a microsecond or two). Every ``_VERIFY_EVERY`` such calls, and
# for a call with other objects (a weight viewed anew, a scalar computed
# anew), the whole plan is compared (``_fits``): that tells a weight whose
# attributes or shape changed in place.

_MAX_PLANS = 256  # of one entry and way of passing its arguments
_MAX_ALIASES = 8  # sets of other objects one plan is filed under
_VERIFY_EVERY = 64
_SCALARS = (type(None), bool, int, float, str, bytes)
_MISSING = object()
# What `_enter` answers while the warm-up is off, and for how many calls of
# the entry that is not asked again (asking reads the environment).
_OFF = (None, False, True)
_ASK_AGAIN_AFTER = 1024


def _tensor_props(tensor) -> tuple:
    """What a signature holds of a tensor without a token dimension."""
    address = tensor.data_ptr()
    return (
        type(tensor),
        tensor.shape,
        tensor.stride(),
        tensor.dtype,
        tensor.device.type,
        _ALIGN if not address else min(_ALIGN, address & -address),
        tensor.requires_grad,
    )


def _plain_attrs(tensor) -> tuple | None:
    """(how many attributes a tensor has, those of them a signature holds),
    or None where one of those is no plain value (a plan compares them at
    every call, and keeps them)."""
    extra = getattr(tensor, "__dict__", None) or {}
    attrs = dict(_attrs(extra))
    for value in attrs.values():
        items = value if type(value) is tuple else (value,)
        if not all(isinstance(item, _SCALARS) for item in items):
            return None
    return len(extra), attrs


def _rows(shape, lead: int) -> int:
    return shape[0] if lead == 1 else math.prod(shape[:lead])


def _plan(values, specs, m: int | None) -> tuple | None:
    """The plan of a settled call of ``values`` (``specs``: theirs in its
    signature) at M = ``m``, or None where one of them has none: (the
    argument M is read from and its leading dimensions, the checks)."""
    import torch

    checks, source = [], None
    for at, (value, spec) in enumerate(zip(values, specs)):
        if isinstance(spec, StandIn):
            checks.append((3, None, None, None))
        elif isinstance(value, torch.Tensor):
            attrs = _plain_attrs(value)
            if not isinstance(spec, TensorSpec) or attrs is None:
                return None  # normalized or opaque
            if spec.token_dim is None:
                checks.append((1, weakref.ref(value), _tensor_props(value), attrs))
            elif (
                spec.token_dim == 0
                and value.is_contiguous()
                and spec.align == _ALIGN
                and not attrs[0]
                and not value.requires_grad
                and value.device.type in ("cuda", "cpu")
            ):
                shape = value.shape
                dense = (type(value), value.dtype, shape[spec.lead :], value.is_cuda)
                checks.append((2, dense, spec.lead, spec.token_pad))
                if source is None and _rows(shape, spec.lead) == m:
                    source = (at, spec.lead)
            else:
                return None
        elif (
            isinstance(value, _SCALARS)
            or isinstance(spec, (EnumSpec, tuple))
            and (isinstance(spec, EnumSpec) or spec[0] == "torch")
        ):
            if value != value:  # NaN: equal to nothing
                return None
            checks.append((0, value, type(value), None))
        else:
            return None
    if source is None:
        source = (0, 0)  # no token argument: M is nothing the checks read
    return (*source, tuple(checks))


def _fits(plan: tuple, values) -> bool:
    """Whether a call of ``values`` is the settled call of the plan. (This
    runs at every launch: some microseconds.)"""
    at, lead, checks = plan
    m = 0
    if lead:
        shape = getattr(values[at], "shape", ())
        if len(shape) < lead:
            return False
        m = shape[0] if lead == 1 else math.prod(shape[:lead])
    for value, (kind, a, b, c) in zip(values, checks):
        if kind == 0:
            if value is not a and (type(value) is not b or value != a):
                return False
        elif kind == 1:
            # The settled call's own tensor (a weight a model passes at
            # every call), or one like it.
            if a() is value:
                if value.shape != b[1] or value.dtype is not b[3]:
                    return False
            elif type(value) is not b[0] or _tensor_props(value) != b:
                return False
            extra = getattr(value, "__dict__", None)
            if extra or c[0]:
                if extra is None or len(extra) != c[0]:
                    return False
                for name, attr in c[1].items():
                    now = extra.get(name, _MISSING)
                    if now is not attr and (type(now) is not type(attr) or now != attr):
                        return False
        elif kind == 3:
            if value is None:
                return False
        else:
            cls, dtype, rest, cuda = a
            if type(value) is not cls:
                return False
            shape = value.shape
            rows = shape[0] if b == 1 and len(shape) else math.prod(shape[:b])
            if (
                len(shape) != b + len(rest)
                or rows != (m if c == 1 else -(-m // c) * c)
                or shape[b:] != rest
                or value.dtype is not dtype
                or not value.is_contiguous()
                or value.data_ptr() & (_ALIGN - 1)
                or value.requires_grad
                or value.is_cuda is not cuda
                or getattr(value, "__dict__", None)
            ):
                return False
    return True


def _token_checks(plan: tuple) -> tuple:
    """What :func:`_tokens_fit` reads of a plan: where M is read from, and
    each token tensor's (index, class, dtype, inner shape, leading
    dimensions, padding), each hook's (index, None)."""
    at, lead, checks = plan
    tokens = []
    for index, (kind, a, b, c) in enumerate(checks):
        if kind == 2:
            tokens.append((index, a[0], a[1], a[2], b, c))
        elif kind == 3:
            tokens.append((index, None, None, None, 0, 0))
    return at, lead, tuple(tokens)


def _tokens_fit(tokens: tuple, values) -> bool:
    """:func:`_fits` for a call whose fixed arguments are the settled
    call's own objects: its token tensors' shape, dtype and layout
    (``tokens``: :func:`_token_checks`). (This runs at every launch.)"""
    at, lead, checks = tokens
    m = 0
    if lead:
        shape = getattr(values[at], "shape", ())
        if len(shape) < lead:
            return False
        m = shape[0] if lead == 1 else math.prod(shape[:lead])
    for index, cls, dtype, rest, lead, pad in checks:
        value = values[index]
        if cls is None:
            if value is None:
                return False
            continue
        if type(value) is not cls:
            return False
        shape = value.shape
        rows = shape[0] if lead == 1 and len(shape) else math.prod(shape[:lead])
        if (
            len(shape) != lead + len(rest)
            or rows != (m if pad == 1 else -(-m // pad) * pad)
            or shape[lead:] != rest
            or value.dtype is not dtype
            or not value.is_contiguous()
            or value.data_ptr() & (_ALIGN - 1)
        ):
            return False
    return True


class _Way:
    """The settled calls of an entry whose arguments are passed one way
    (so many positionally, these by keyword): their plans, as records
    [plan, signature, held to strict mode, calls until it is compared whole
    again, sets of objects it is filed under, its token checks], and those
    records by the identity of their fixed arguments (the arguments at
    ``fixed``)."""

    __slots__ = ("fixed", "pick", "plans", "by_identity", "_refs")

    def __init__(self, plan: tuple):
        self.fixed = tuple(at for at, check in enumerate(plan[2]) if check[0] < 2)
        # The fixed arguments of a call, as a tuple.
        if len(self.fixed) > 1:
            self.pick = operator.itemgetter(*self.fixed)
        else:
            self.pick = lambda values, fixed=self.fixed: tuple(
                values[at] for at in fixed
            )
        self.plans: list = []
        self.by_identity: dict = {}
        self._refs: dict = {}

    def identity(self, values) -> tuple:
        return tuple(map(id, self.pick(values)))

    def settled(self, values):
        """The record of the settled call ``values`` are a call of, or
        None."""
        record = self.by_identity.get(tuple(map(id, self.pick(values))))
        if record is not None:
            record[3] -= 1
            if record[3] >= 0:
                if _tokens_fit(record[5], values):
                    return record
            elif _fits(record[0], values):
                record[3] = _VERIFY_EVERY
                return record
            else:  # changed in place since
                self.forget(record)
        for record in self.plans:
            if _fits(record[0], values):
                self.file(record, values)
                return record
        return None

    def add(self, plan: tuple, signature, held: bool, values) -> None:
        if len(self.plans) >= _MAX_PLANS:
            self.forget(self.plans[0])  # the oldest makes room
        record = [plan, signature, held, _VERIFY_EVERY, 0, _token_checks(plan)]
        self.plans.append(record)
        self.file(record, values)

    def file(self, record: list, values) -> None:
        """File ``record`` under the fixed arguments of ``values``, while
        they live: an object's identity is another's once it is gone."""
        if record[4] >= _MAX_ALIASES or self.fixed != tuple(
            at for at, check in enumerate(record[0][2]) if check[0] < 2
        ):
            return  # a caller of new objects at every call, or other tokens
        identity = self.identity(values)
        by_identity, refs = self.by_identity, self._refs

        def gone(_ref, identity=identity):
            by_identity.pop(identity, None)
            refs.pop(identity, None)

        # A tensor is watched; a scalar (an enum, a dtype) is kept.
        checks = record[0][2]
        refs[identity] = [
            weakref.ref(values[at], gone) if checks[at][0] == 1 else values[at]
            for at in self.fixed
        ]
        by_identity[identity] = record
        record[4] += 1

    def forget(self, record: list) -> None:
        self.plans.remove(record)
        for identity in [k for k, v in self.by_identity.items() if v is record]:
            del self.by_identity[identity]
            self._refs.pop(identity, None)


def _enter(name: str, entry: Entry, binder: _Binder, plans: dict, args, kwargs):
    """An entry call no plan tells: (its signature, warmed up; whether its
    launches are held to strict mode; whether the warm-up is off). The
    signature is None where this call is not warmed up (the warm-up off,
    skipped or failed, under torch.compile, or a call the signature cannot
    be made of)."""
    import torch

    from . import aot_warm_up

    if not _enabled(entry):
        return _OFF
    try:
        if torch.compiler.is_compiling():
            return None, False, False
        signature = capture(name, entry, binder.bind(args, kwargs))
    except Exception as error:  # noqa: BLE001  the call goes on without it
        logger.debug(f"FlyDSL AOT warm-up: no signature of a {name} call: {error}")
        return None, False, False
    outcome = warm_up_call(signature, on=True)
    if outcome is None or outcome == aot_warm_up.OFF:
        return None, False, False  # not settled: a later call asks again
    # The settled signature this call is one of, which may leave open less
    # than the call's own (``covers``): the plan holds the next call to it.
    m, signature = signature.m, (_known(signature) or (signature,))[0]
    specs = dict(signature.args)
    if outcome not in (aot_warm_up.WARMED_UP, aot_warm_up.ALREADY_WARMED_UP):
        # Not warmed up (skipped, no job, failed): nothing to hold its
        # launches to in strict mode.
        signature = None
    held = signature is not None and strict()
    try:
        values = (*args, *kwargs.values())
        names = (*binder.positional[: len(args)], *kwargs)
        plan = _plan(values, [specs.get(n) for n in names], m)
    except Exception:  # noqa: BLE001  no plan: the signature is made each call
        plan = None
    if plan is not None:
        way = plans.setdefault((len(args), *kwargs), _Way(plan))
        way.add(plan, signature, held, values)
    return signature, held, False


def replayed_entry(name: str):
    """Make the function ``ENTRIES[name]`` names warm its calls up. The
    outermost warmed-up entry call of a thread is the one replayed; those it
    makes are part of it. (Strict mode is read when a call settles.)"""
    entry = ENTRIES[name]
    instance = entry.kind == "instance"

    def wrap(fn):
        binder = _Binder(fn, skip_self=instance)
        plans: dict = {}  # how a call passes its arguments -> its _Way
        off = [0]  # calls left until the switches are read again

        @functools.wraps(fn)
        def call(*args, **kwargs):
            # The replay process itself, and a call inside an entry's, only
            # pay these tests.
            if not _ACTIVE or getattr(_local, "depth", 0):
                return fn(*args, **kwargs)
            if off[0]:
                off[0] -= 1
                return fn(*args, **kwargs)
            rest = args[1:] if instance else args
            signature = held = None
            try:
                way = plans.get((len(rest), *kwargs))
                record = way and way.settled((*rest, *kwargs.values()))
                if record:
                    signature, held = record[1], record[2]
                else:
                    signature, held, is_off = _enter(
                        name, entry, binder, plans, rest, kwargs
                    )
                    if is_off:
                        off[0] = _ASK_AGAIN_AFTER
            except Exception as error:  # noqa: BLE001  the call goes on without it
                logger.debug(f"FlyDSL AOT warm-up of a {name} call: {error}")
                signature = held = None
            if signature is None:
                # Not warmed up: the entries it calls warm their own calls.
                return fn(*args, **kwargs)
            if instance:
                args[0]._flydsl_call_signature = signature
            _local.depth = 1
            try:
                if not held:
                    return fn(*args, **kwargs)
                _install_compile_hook()
                with _inside(signature):
                    return fn(*args, **kwargs)
            finally:
                _local.depth = 0

        call.__wrapped_entry__ = name
        _wrapped[name] = call
        return call

    return wrap


def strict_methods(*names: str):
    """For an instance entry: its methods run inside its signature, so that
    strict mode names it at a launch they build."""

    def wrap(cls):
        for method_name in names:
            method = getattr(cls, method_name)

            def make(method):
                @functools.wraps(method)
                def call(self, *args, **kwargs):
                    signature = getattr(self, "_flydsl_call_signature", None)
                    if signature is None or not strict():
                        return method(self, *args, **kwargs)
                    _install_compile_hook()
                    with _inside(signature):
                        return method(self, *args, **kwargs)

                return call

            setattr(cls, method_name, make(method))
        return cls

    return wrap


# A replay process (and a prebuild) never warms up: read once, at import.
_ACTIVE = os.environ.get("AITER_AOT_REPLAY") != "1"
