# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Warm a FlyDSL op up by replaying the call its caller really makes.

The public entries that pick and launch FlyDSL kernels (``fused_moe``, the
moev2 ``fused_moe``, ``_fused_moe_impl``, ``MegaMoEV2``; :data:`ENTRIES`)
are wrapped by :func:`replayed_entry`. The first call of a process with a
given *call signature* builds, before it launches anything, the AOT entries
that call can launch at any token count, and later calls with that
signature go straight on::

    signature = every argument of the call, the token count M left out
              + the device (arch, CU count, name) and the EP world size

No list picks the arguments: the whole bound call (defaults applied) is
abstracted value by value (:func:`spec_of`). A tensor is its shape, with the
token dimension blanked where the entry declares one (``tokens``), its dtype,
its layout (strides, dense dimensions recomputed for another M), the
alignment of its address, its Python attributes (``is_shuffled``, ...) and
whether it is there at all; a scalar, string, enum, dtype, tuple, dict or
dataclass is its value. An argument added to an entry later is in the
signature without anything here changing. Values that are no property of
the call (``data_ptr``, a pointer passed as an int an entry names in
``volatile``) are left out, so that the signature is stable from call to
call.

The warm-up (:func:`warm_up_call`) writes the signature to a file in the AOT
cache directory and runs ``aiter.aot.flydsl.call_replay`` for it, in a
process of its own (``aot_warm_up._replay``). That replay calls the same
entry function on FakeTensors under ``COMPILE_ONLY``, at every token count
the runtime may tell apart (from 0 to ``AITER_FLYDSL_AOT_WARM_UP_MAX_M``),
and builds the entries those calls request. Its stamp is made of the
signature, the tuned tables the entry reads, the toolchain, the aiter
sources and the variables they name (``aot_warm_up._stamp``): another
process with the same call finds it and replays nothing.

``AITER_FLYDSL_AOT_STRICT=1``: a FlyDSL kernel that is still built (or
traced on an AOT miss, or compiled on the JIT path) while such an entry
runs, after its warm-up, raises :class:`StrictCompileError`, naming the
kernel and the call signature. For validation; off by default.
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
import logging
import math
import os
import pickle
import threading
from pathlib import Path

logger = logging.getLogger("aiter")

STRICT_ENV = "AITER_FLYDSL_AOT_STRICT"
MAX_M_ENV = "AITER_FLYDSL_AOT_WARM_UP_MAX_M"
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


@dataclasses.dataclass(frozen=True)
class Entry:
    """A public entry whose calls are replayed.

    ``target``: ``module:qualname`` of the function (or class, for
    ``kind="instance"``) the replay calls. ``tokens``: the arguments whose
    dimension 0 is the token count M; ``maybe_tokens``: those that have a
    token dimension when they have M rows (an activation scale per token, or
    a per-tensor one). ``volatile``: arguments whose value is no property of
    the call (a device address passed as an int): the signature holds only
    whether they are set. ``normalize``: arguments the replay replaces by a
    value that builds the same kernels (a MegaMoE instance's rank: the
    kernels take the rank at launch). ``tables``: ``module:function`` naming
    the tuned tables the entry's host code reads, whose contents the stamp
    holds. ``archs``: the archs with a replay (empty: every arch).
    ``opaque_when_set``: arguments that, when set, make the call one no
    replay remakes (the EP scatter context: an arena address and this step's
    shape), so it is not warmed up and its launches build what they miss."""

    target: str
    kind: str = "call"
    tokens: tuple = ()
    maybe_tokens: tuple = ()
    volatile: tuple = ()
    normalize: tuple = ()
    tables: str | None = None
    archs: tuple = ()
    switch: str = "AITER_FLYDSL_AOT_WARM_UP_SHAPES"
    opaque_when_set: tuple = ()


_MOE_TOKENS = ("hidden_states", "topk_weight", "topk_ids")
_MOE_MAYBE = ("output", "a1_scale", "a2_scale")
_MOE_TABLES = "aiter.aot.flydsl.moe:default_csvs"

ENTRIES = {
    "fused_moe": Entry(
        "aiter.fused_moe:fused_moe",
        tokens=_MOE_TOKENS,
        maybe_tokens=_MOE_MAYBE,
        tables=_MOE_TABLES,
        opaque_when_set=("stage2_scatter",),
    ),
    "fused_moe_impl": Entry(
        "aiter.fused_moe:_fused_moe_impl",
        tokens=_MOE_TOKENS,
        maybe_tokens=_MOE_MAYBE,
        tables=_MOE_TABLES,
        opaque_when_set=("stage2_scatter",),
    ),
    "moev2_fused_moe": Entry(
        "aiter.moev2.api:fused_moe",
        tokens=_MOE_TOKENS,
        maybe_tokens=_MOE_MAYBE,
        tables=_MOE_TABLES,
        opaque_when_set=("stage2_scatter",),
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
    dimension ``token_dim``; ``strides`` has None where the dimension is
    dense (its stride follows from the sizes inside it), else the stride.
    ``align`` is the largest power of two (up to 16) dividing its address;
    ``attrs`` its Python attributes."""

    shape: tuple
    strides: tuple
    order: tuple
    dtype: object
    device: str
    token_dim: int | None
    align: int
    attrs: tuple = ()
    requires_grad: bool = False
    cls: str = "torch.Tensor"

    def __repr__(self) -> str:
        shape = ",".join("M" if s is None else str(s) for s in self.shape)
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
class Volatile:
    """A value left out of the signature (``Entry.volatile``): set or not."""

    is_set: bool


_NAN = ("nan",)
_PLAIN = (str, bytes, type(None))


def _token_dim(tensor, m: int, must: bool) -> int | None:
    """The token dimension of an argument the entry names: dimension 0 of a
    ``tokens`` argument with M rows; for a ``maybe_tokens`` one with two or
    more dimensions, the one dimension of size M, or dimension 0 when several
    have it (M = 1)."""
    shape = tensor.shape
    if must:
        return 0 if len(shape) and shape[0] == m else None
    if len(shape) < 2:
        return None
    sized = [d for d, s in enumerate(shape) if s == m]
    if not sized:
        return None
    return 0 if 0 in sized else sized[0]


# The alignment of an address the signature tells apart, up to that of the
# widest vector load (16 bytes): a view at another offset of its storage may
# take another kernel. Coarser alignment would tell fresh allocations apart
# (the CPU allocator's are 64-byte aligned, the caching allocator's 512).
_ALIGN = 16

# What a FakeTensor (a replay's tensor, a test's) holds in its ``__dict__``.
_FAKE_TENSOR_ATTRS = frozenset(
    {"fake_mode", "fake_device", "constant", "real_tensor", "pytype", "dispatch_keys"}
)


def _tensor_spec(tensor, token_dim) -> TensorSpec:
    try:
        address = tensor.data_ptr()
    except Exception:  # noqa: BLE001  a meta tensor, a tensor of no storage
        address = 0
    align = _ALIGN if not address else min(_ALIGN, address & -address)
    attrs = ()
    extra = getattr(tensor, "__dict__", None)
    if extra:
        # The caller's own attributes (``is_shuffled``, a layout tag): not
        # torch's private ones, nor those a FakeTensor carries itself.
        # A callable (vLLM's ``weight_loader``) or another value no replay
        # can remake is no layout tag the host code reads: left out.
        attrs = tuple(
            sorted(
                (k, spec)
                for k, spec in (
                    (k, spec_of(v))
                    for k, v in extra.items()
                    if not k.startswith("_")
                    and k not in _FAKE_TENSOR_ATTRS
                    and not callable(v)
                )
                if _replayable(spec)
            )
        )
    return _tensor_spec_of(
        type(tensor),
        tuple(tensor.shape),
        tensor.stride(),
        tensor.dtype,
        tensor.device.type,
        token_dim,
        align,
        attrs,
        tensor.requires_grad,
    )


@functools.lru_cache(maxsize=4096)
def _tensor_spec_of(
    cls, shape, stride, dtype, device, token_dim, align, attrs, requires_grad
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
        f"{cls.__module__}.{cls.__qualname__}",
    )


def _same(value, token_dim):
    return value


def _float_spec(value, token_dim):
    return _NAN if math.isnan(value) else ("float", value)


def _torch_spec(value, token_dim):
    return ("torch", str(value))


# The spec of a value by its exact type, for the types an entry call passes
# most (each launch of an entry asks for the spec of every argument);
# :func:`_spec_of` adds a tensor or an enum type when it meets one.
_BY_TYPE = {
    type(None): _same,
    str: _same,
    bytes: _same,
    bool: _same,
    int: lambda value, token_dim: ("int", value),
    float: _float_spec,
}


def spec_of(value, token_dim=None):
    """``value`` as the signature holds it: hashable, picklable data from
    which the replay remakes an equivalent value (:func:`remake`)."""
    by_type = _BY_TYPE.get(type(value))
    if by_type is not None:
        return by_type(value, token_dim)
    return _spec_of(value, token_dim)


def _spec_of(value, token_dim):
    import torch

    cls = type(value)
    if isinstance(value, torch.Tensor):
        if cls is torch.Tensor or cls is torch.nn.Parameter:
            _BY_TYPE[cls] = _tensor_spec
        return _tensor_spec(value, token_dim)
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
    if isinstance(value, enum.Enum):
        _BY_TYPE[cls] = lambda value, token_dim: EnumSpec(type(value), value.name)
        return EnumSpec(cls, value.name)
    if hasattr(cls, "__members__") and hasattr(value, "value"):
        # A pybind11 enum (ActivationType, QuantType, ...).
        _BY_TYPE[cls] = lambda value, token_dim: EnumSpec(type(value), int(value.value))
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
        return ObjectSpec(cls, tuple((k, spec_of(v)) for k, v in zip(value._fields, value)))
    if isinstance(value, functools.partial) or inspect.isroutine(value) or (
        isinstance(value, type)
    ):
        # A module-level function or class pickles by its name; a closure,
        # a lambda or a bound method of a live object does not.
        try:
            return ObjectSpec(
                ("callable", getattr(value, "__module__", ""),
                 getattr(value, "__qualname__", repr(type(value)))),
                pickled=pickle.dumps(value, protocol=4),
            )
        except Exception:  # noqa: BLE001
            return Opaque(f"{getattr(value, '__module__', '')}.{getattr(value, '__qualname__', cls.__qualname__)}")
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
        self.defaults = {
            p.name: p.default for p in params if p.default is not p.empty
        }
    def bind(self, args, kwargs) -> dict:
        """Every parameter by name; a keyword of ``**kwargs`` by its own."""
        if len(args) > len(self.positional):
            raise Unreplayable("positional arguments past the named ones")
        bound = dict(self.defaults)
        bound.update(zip(self.positional, args))
        bound.update(kwargs)
        return bound


def capture(name: str, entry: Entry, bound: dict) -> CallSignature:
    """The signature of a call of ``entry`` with arguments ``bound``."""
    import torch

    m = None
    for arg in entry.tokens:
        value = bound.get(arg)
        if isinstance(value, torch.Tensor) and value.dim():
            m = int(value.shape[0])
            break
    tokens, maybe = entry.tokens, entry.maybe_tokens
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
            if arg in dict(entry.normalize):
                value = dict(entry.normalize)[arg]
            if arg in entry.volatile:
                args.append((arg, Volatile(bool(value))))
                continue
        token_dim = None
        if m is not None and isinstance(value, torch.Tensor):
            if arg in tokens or arg in maybe:
                token_dim = _token_dim(value, m, arg in tokens)
        spec = spec_of(value, token_dim)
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
        (*entry.opaque_when_set, *(k for k, _ in entry.normalize), *entry.volatile)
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


def _rebuild_tensor(spec: TensorSpec, m: int | None):
    import torch

    shape = list(spec.shape)
    if spec.token_dim is not None:
        shape[spec.token_dim] = m
    # The dense dimensions take the extent of those inside them, innermost
    # first as they were captured; the others keep their stride.
    stride = [0] * len(shape)
    extent = 1
    for d in spec.order:
        stride[d] = extent if spec.strides[d] is None else spec.strides[d]
        extent = stride[d] * shape[d]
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
    if isinstance(spec, Volatile):
        # An address nothing dereferences under a dry run: set or not.
        return 1 << 44 if spec.is_set else 0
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
    if isinstance(spec, TensorSpec):
        return _rebuild_tensor(spec, m)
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


def remake_call(signature: CallSignature, m: int | None) -> dict:
    """The keyword arguments of a call of the signature at M = ``m``."""
    return {name: remake(spec, m) for name, spec in signature.args}


# --- The warm-up ---------------------------------------------------------

# Signatures (``CallSignature.key()``) whose warm-up is settled in this
# process, and what it came to.
_settled: dict = {}
_settled_lock = threading.Lock()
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
    """Strict mode also watches FlyDSL's own compile, which kernels that go
    through no AOT cache reach on a miss of FlyDSL's cache."""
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
    key = signature.key()
    outcome = _settled.get(key)
    if outcome is not None:
        return outcome
    return aot_warm_up._settle(
        _settled, key, signature.describe(), lambda: _warm_up(entry, signature)
    )


def _tables(entry: Entry) -> tuple:
    if entry.tables is None:
        return ()
    try:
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
    stamp = aot_warm_up._stamp(
        f"call:{signature.entry}",
        tables,
        [arch, f"cu_num={cu}", signature.digest()],
        False,
    )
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
        return aot_warm_up._replay(
            REPLAY_MODULE,
            (),
            arch,
            cu,
            stamp,
            workers=aot_warm_up._workers(),
            extra=("--spec", str(path)),
        )

    return aot_warm_up._run_once(what, stamp, replay)


@contextlib.contextmanager
def _inside(signature):
    token = _current.set(signature)
    try:
        yield
    finally:
        _current.reset(token)


def _enter(name: str, entry: Entry, binder: _Binder, args, kwargs):
    """The signature of an entry call, warmed up; None where this call is not
    warmed up (the warm-up off, skipped or failed, under torch.compile, or a
    call the signature cannot be made of)."""
    try:
        import torch

        if torch.compiler.is_compiling() or not _enabled(entry):
            return None
        signature = capture(name, entry, binder.bind(args, kwargs))
    except Exception as error:  # noqa: BLE001  the call goes on without it
        logger.debug(f"FlyDSL AOT warm-up: no signature of a {name} call: {error}")
        return None
    from . import aot_warm_up

    outcome = warm_up_call(signature, on=True)
    if outcome not in (aot_warm_up.WARMED_UP, aot_warm_up.ALREADY_WARMED_UP):
        # Not warmed up (off, skipped, no job, failed): nothing to hold its
        # launches to in strict mode.
        return None
    return signature


def replayed_entry(name: str):
    """Make the function ``ENTRIES[name]`` names warm its calls up. The
    outermost entry call of a thread is the one replayed; those it makes are
    part of it."""
    entry = ENTRIES[name]

    def wrap(fn):
        binder = _Binder(fn, skip_self=entry.kind == "instance")

        @functools.wraps(fn)
        def call(*args, **kwargs):
            if getattr(_local, "depth", 0):
                return fn(*args, **kwargs)
            _local.depth = 1
            try:
                # The replay process itself, and every process with the
                # warm-up off, only pay the attribute test above.
                if not _ACTIVE:
                    return fn(*args, **kwargs)
                rest = args[1:] if entry.kind == "instance" else args
                signature = _enter(name, entry, binder, rest, kwargs)
                if signature is None:
                    return fn(*args, **kwargs)
                if entry.kind == "instance":
                    args[0]._flydsl_call_signature = signature
                if not strict():
                    return fn(*args, **kwargs)
                _install_compile_hook()
                with _inside(signature):
                    return fn(*args, **kwargs)
            finally:
                _local.depth = 0

        call.__wrapped_entry__ = name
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
