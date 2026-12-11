# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The signature of an entry call: what a warm-up replays (``call_warm_up``).

::

    signature = every parameter of the entry, the token count M left out
              + the device (arch, CU count, name)

Every parameter of the entry is in the signature, by name, defaults applied
(:class:`Binder`): a parameter added to an entry later is in it without
anything here changing. What a parameter's *value* may be is a closed set,
each written as JSON (:func:`to_json`, :func:`from_json`) and remade by its
own constructor, never by reflection or pickle:

==================  =====================================================
None, bool, str     itself
int, float          ``IntSpec`` / ``FloatSpec`` (NaN equal to itself)
enum                ``EnumSpec``: its class by ``module:qualname``, its
                    member by name (a pybind11 enum: by value)
torch.dtype/device  ``TorchSpec``
tuple, list, dict   ``SeqSpec`` / ``DictSpec`` of the above (string keys)
tensor              ``TensorSpec``: shape (the token dimension blanked
                    where the entry declares one), dtype, device type,
                    layout (which dimensions are dense, the strides of
                    the others), the alignment of its address up to 16
                    bytes (host code takes another path, or refuses, by
                    ``data_ptr() % 16`` and ``% 4``), and the attributes
                    of ``TENSOR_ATTRS`` it carries
a caller's hook     ``StandIn``: what the entry declares in its place
k * M               ``TokenMultiple``: an item the entry declares a whole
                    multiple of the token count (``Entry.scaled``)
anything else       ``Opaque``: the call is not replayed
==================  =====================================================

Left out because no kernel is picked by them, and they differ from call to
call or from rank to rank: a tensor's data and address, ``requires_grad``,
any attribute a framework hangs on a tensor that is not in ``TENSOR_ATTRS``.
"""

from __future__ import annotations

import dataclasses
import enum
import functools
import hashlib
import importlib
import inspect
import json
import math

FORMAT = 1  # of the JSON a signature is written as

# The attributes host code reads off a weight tensor to pick kernels
# (``getattr(w1, "is_shuffled", False)``, ...). One list for every entry:
# ``tests/test_flydsl_call_warm_up.py`` scans the entries' host code for a
# ``getattr`` of a tensor attribute that is not here.
TENSOR_ATTRS = (
    "is_shuffled",
    "gate_up_interleave",
    "aiter_shuffle_layout",
    "aiter_shuffle_is_guinterleave",
    "a8w4_gfx942_layout",
    "inter_real",
)

# The alignment of an address the signature tells apart: that of the widest
# check host code makes (``data_ptr() % 16``). A fresh allocation is aligned
# further (64 bytes on the CPU, 512 in the caching allocator), so this tells
# apart only a view at an odd offset of its storage.
ALIGN = 16

# The row blocks callers pad a token argument to, tried first: a row for an
# odd M, the 32 rows of an MX scale block, the 256 of a tile.
_PADS = (2, 32, 256)


class Unreplayable(Exception):
    """A call no signature can be made of, or a value no replay remakes."""


# --- Specs -----------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class IntSpec:
    value: int

    def __repr__(self) -> str:
        return str(self.value)


@dataclasses.dataclass(frozen=True)
class FloatSpec:
    """A float by its ``repr`` (so that NaN equals itself, and -0.0 is not
    0.0)."""

    text: str

    def __repr__(self) -> str:
        return self.text


@dataclasses.dataclass(frozen=True)
class TorchSpec:
    kind: str  # "dtype" | "device"
    name: str

    def __repr__(self) -> str:
        return self.name


@dataclasses.dataclass(frozen=True)
class EnumSpec:
    cls: str  # module:qualname
    name: str | None  # an enum.Enum member
    value: int | None = None  # a pybind11 enum's

    def __repr__(self) -> str:
        member = self.name if self.name is not None else self.value
        return f"{self.cls.rpartition(':')[2]}.{member}"


@dataclasses.dataclass(frozen=True)
class SeqSpec:
    kind: str  # "tuple" | "list"
    items: tuple

    def __repr__(self) -> str:
        inner = ", ".join(map(repr, self.items))
        return f"({inner})" if self.kind == "tuple" else f"[{inner}]"


@dataclasses.dataclass(frozen=True)
class DictSpec:
    items: tuple  # ((key, spec), ...) sorted by key

    def __repr__(self) -> str:
        return "{" + ", ".join(f"{k}: {v!r}" for k, v in self.items) + "}"


@dataclasses.dataclass(frozen=True)
class Opaque:
    """A value no replay can remake: the signature names its type only."""

    type_name: str


@dataclasses.dataclass(frozen=True)
class StandIn:
    """A hook of the caller's that is set (``Entry.stand_ins``): the replay
    passes ``target`` (``module:function``) for it."""

    target: str


@dataclasses.dataclass(frozen=True)
class TokenMultiple:
    """An int that is ``factor`` times the token count M (``Entry.scaled``):
    a replay at M passes ``factor * M``."""

    factor: int

    def __repr__(self) -> str:
        return f"{self.factor}*M"


@dataclasses.dataclass(frozen=True)
class TensorSpec:
    """A tensor of a call, without its data. ``shape`` has None at the token
    dimension ``token_dim``, whose size is M rounded up to a multiple of
    ``token_pad`` (a scale padded to whole blocks of rows); ``strides`` has
    None where the dimension is dense (its stride follows from the sizes
    inside it), else the stride; ``order`` is the dimensions innermost
    first. ``lead``: how many leading dimensions the token dimension stands
    for (``Entry.flat``: ``shape`` is that of the tensor flattened)."""

    shape: tuple
    strides: tuple
    order: tuple
    dtype: str
    device: str
    token_dim: int | None = None
    align: int = ALIGN
    attrs: tuple = ()
    token_pad: int = 1
    lead: int = 1

    def __repr__(self) -> str:
        m = "M" if self.token_pad == 1 else f"M^{self.token_pad}"
        if self.lead > 1:
            m = f"{m}:{self.lead}d"
        shape = ",".join(m if s is None else str(s) for s in self.shape)
        strides = ",".join("*" if s is None else str(s) for s in self.strides)
        extra = f" {dict(self.attrs)}" if self.attrs else ""
        align = "" if self.align == ALIGN else f", align={self.align}"
        return f"Tensor[{shape}]({self.dtype}, strides={strides}{align}{extra})"


def _flat(shape) -> tuple:
    """``shape`` with all its dimensions but the last as one."""
    return (math.prod(shape[:-1]), shape[-1])


def token_dim(shape, m: int, must: bool) -> tuple:
    """(token dimension, padding) of an argument the entry declares. A
    ``tokens`` argument (``must``) has M rows, or M rounded up to a multiple
    of a power of two: one of ``_PADS``, else the smallest that fits. One
    call does not tell which: a later call the guess does not fit is not
    covered by this signature (``covers``) and is replayed as its own.
    A ``maybe_tokens`` one with two or more dimensions has the token
    dimension when it has M rows. (None, 1): no token dimension."""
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


def _tensor_spec(tensor, token=None) -> TensorSpec:
    dim, pad, lead = token or (None, 1, 1)
    shape, stride = tuple(tensor.shape), tuple(tensor.stride())
    if lead > 1:
        shape, stride = _flat(shape), (shape[-1], 1)
    try:
        address = tensor.data_ptr()
    except Exception:  # noqa: BLE001  a meta tensor, a tensor of no storage
        address = 0
    align = ALIGN if not address else min(ALIGN, address & -address)
    attrs = ()
    extra = getattr(tensor, "__dict__", None)
    if extra:
        # (By name: as a signature read back from its file has them.)
        attrs = tuple(
            (name, spec_of(extra[name]))
            for name in sorted(TENSOR_ATTRS)
            if name in extra
        )
    return _tensor_spec_of(
        shape,
        stride,
        str(tensor.dtype),
        tensor.device.type,
        dim,
        align,
        attrs,
        pad,
        lead,
    )


@functools.lru_cache(maxsize=4096)
def _tensor_spec_of(
    shape, stride, dtype, device, dim, align, attrs, pad, lead
) -> TensorSpec:
    # Innermost first: a dimension is dense if its stride is the extent of
    # those inside it, which then holds for any size of the token dimension.
    # A dimension of size 1 has no stride of its own: it is taken outermost.
    # The token dimension is no such dimension, whatever its size in this
    # call (a call of one token makes the signature a call of five does):
    # at one token it comes after the dimensions of other sizes, as the
    # outer dimension it is in every layout a caller passes, and is strided
    # only where its stride is past the extent of those (a row of a wider
    # buffer); what torch reports for it below that says nothing.
    fixed_one = [shape[d] == 1 and d != dim for d in range(len(shape))]
    one_token = dim is not None and shape[dim] == 1
    order = sorted(
        range(len(shape)),
        key=lambda d: (
            fixed_one[d],
            one_token and d == dim,
            stride[d],
            shape[d],
            -d,
        ),
    )
    strides = [None] * len(shape)
    extent = 1
    for d in order:
        if fixed_one[d]:
            continue
        dense = stride[d] == extent or (one_token and d == dim and stride[d] < extent)
        strides[d] = None if dense else stride[d]
        extent = max(stride[d], extent) * shape[d] if dense else stride[d] * shape[d]
    if dim is not None:
        shape = shape[:dim] + (None,) + shape[dim + 1 :]
    return TensorSpec(
        shape, tuple(strides), tuple(order), dtype, device, dim, align, attrs, pad, lead
    )


def _qualified(cls) -> str:
    return f"{cls.__module__}:{cls.__qualname__}"


def spec_of(value, token=None):
    """``value`` as the signature holds it (see the module doc). ``token``
    is a tensor's (token dimension, padding, leading dimensions), where it
    has a token dimension."""
    if value is None or isinstance(value, (bool, str)):
        return value
    import torch

    if isinstance(value, torch.Tensor):
        return _tensor_spec(value, token)
    if isinstance(value, enum.Enum):
        return EnumSpec(_qualified(type(value)), value.name)
    if isinstance(value, int):
        return IntSpec(int(value))
    if isinstance(value, float):
        return FloatSpec(repr(float(value)))
    if isinstance(value, torch.dtype):
        return TorchSpec("dtype", str(value))
    if isinstance(value, torch.device):
        return TorchSpec("device", str(value))
    cls = type(value)
    if hasattr(cls, "__members__") and hasattr(value, "value"):
        # A pybind11 enum (ActivationType, QuantType, ...).
        return EnumSpec(_qualified(cls), None, int(value.value))
    if cls.__module__ == "numpy" and hasattr(value, "item") and not value.shape:
        return spec_of(value.item())  # a numpy scalar: its value
    if cls in (tuple, list):
        return SeqSpec(cls.__name__, tuple(spec_of(v) for v in value))
    if cls is dict and all(isinstance(k, str) for k in value):
        return DictSpec(tuple(sorted((k, spec_of(v)) for k, v in value.items())))
    return Opaque(f"{cls.__module__}.{cls.__qualname__}")


def replayable(spec) -> bool:
    if isinstance(spec, Opaque):
        return False
    if isinstance(spec, TensorSpec):
        return all(replayable(v) for _, v in spec.attrs)
    if isinstance(spec, SeqSpec):
        return all(replayable(v) for v in spec.items)
    if isinstance(spec, DictSpec):
        return all(replayable(v) for _, v in spec.items)
    return True


# --- JSON ------------------------------------------------------------------


def to_json(spec):
    """``spec`` as JSON data: every field of it, by name."""
    if spec is None or isinstance(spec, (bool, str)):
        return spec
    if isinstance(spec, IntSpec):
        return {"int": spec.value}
    if isinstance(spec, FloatSpec):
        return {"float": spec.text}
    if isinstance(spec, TorchSpec):
        return {spec.kind: spec.name}
    if isinstance(spec, EnumSpec):
        return {"enum": spec.cls, "name": spec.name, "value": spec.value}
    if isinstance(spec, SeqSpec):
        return {spec.kind: [to_json(v) for v in spec.items]}
    if isinstance(spec, DictSpec):
        return {"dict": {k: to_json(v) for k, v in spec.items}}
    if isinstance(spec, Opaque):
        return {"opaque": spec.type_name}
    if isinstance(spec, StandIn):
        return {"stand_in": spec.target}
    if isinstance(spec, TokenMultiple):
        return {"token_multiple": spec.factor}
    if isinstance(spec, TensorSpec):
        data = dataclasses.asdict(spec)
        data["attrs"] = {k: to_json(v) for k, v in spec.attrs}
        return {"tensor": data}
    raise TypeError(f"no JSON for {spec!r}")


def from_json(data):
    """The spec :func:`to_json` wrote ``data`` of."""
    if data is None or isinstance(data, (bool, str)):
        return data
    if not isinstance(data, dict):
        raise ValueError(f"no spec is written {data!r}")
    if "int" in data:
        return IntSpec(int(data["int"]))
    if "float" in data:
        return FloatSpec(str(data["float"]))
    for kind in ("dtype", "device"):
        if kind in data:
            return TorchSpec(kind, data[kind])
    if "enum" in data:
        return EnumSpec(data["enum"], data.get("name"), data.get("value"))
    for kind in ("tuple", "list"):
        if kind in data:
            return SeqSpec(kind, tuple(from_json(v) for v in data[kind]))
    if "dict" in data:
        return DictSpec(
            tuple(sorted((k, from_json(v)) for k, v in data["dict"].items()))
        )
    if "opaque" in data:
        return Opaque(data["opaque"])
    if "stand_in" in data:
        return StandIn(data["stand_in"])
    if "token_multiple" in data:
        return TokenMultiple(int(data["token_multiple"]))
    if "tensor" in data:
        t = dict(data["tensor"])
        return TensorSpec(
            shape=tuple(t["shape"]),
            strides=tuple(t["strides"]),
            order=tuple(t["order"]),
            dtype=t["dtype"],
            device=t["device"],
            token_dim=t["token_dim"],
            align=int(t["align"]),
            attrs=tuple(sorted((k, from_json(v)) for k, v in t["attrs"].items())),
            token_pad=int(t["token_pad"]),
            lead=int(t["lead"]),
        )
    raise ValueError(f"no spec is written {data!r}")


@dataclasses.dataclass(frozen=True)
class CallSignature:
    """What a warm-up replays: the entry (its name, and the module that
    defines it), its bound arguments (:func:`spec_of`), the token count of
    the call that was captured (the replay starts there; no part of what the
    signature is), the device, and the largest token count a replay goes up
    to (``max_m``)."""

    entry: str
    module: str
    args: tuple
    m: int | None
    device: tuple
    max_m: int

    def key(self) -> tuple:
        # A call of more tokens than a replay goes up to is replayed at its
        # own token count: a signature of its own.
        beyond = self.m if self.m is not None and self.m > self.max_m else None
        return (self.entry, self.args, self.device, self.max_m, beyond)

    def to_json(self) -> dict:
        return {
            "format": FORMAT,
            "entry": self.entry,
            "module": self.module,
            "args": [[name, to_json(spec)] for name, spec in self.args],
            "m": self.m,
            "device": dict(self.device),
            "max_m": self.max_m,
        }

    @classmethod
    def from_json(cls, data: dict) -> "CallSignature":
        if data.get("format") != FORMAT:
            raise ValueError(f"a call signature of format {data.get('format')!r}")
        return cls(
            entry=data["entry"],
            module=data["module"],
            args=tuple((name, from_json(spec)) for name, spec in data["args"]),
            m=data["m"],
            device=tuple(data["device"].items()),
            max_m=int(data["max_m"]),
        )

    @functools.cached_property
    def _digest(self) -> str:
        data = self.to_json()
        data["m"] = self.key()[-1]  # the captured M only where it is beyond
        text = json.dumps(data, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()[:24]

    def digest(self) -> str:
        """Names the signature's stamp: of every field of every spec (their
        reprs are short, for logs), the captured token count aside."""
        return self._digest

    def describe(self) -> str:
        args = ", ".join(f"{name}={value!r}" for name, value in self.args)
        device = ", ".join(f"{k}={v}" for k, v in self.device)
        return f"{self.entry}({args}) [M={self.m}; {device}]"


# --- Capturing a call ------------------------------------------------------


class Binder:
    """Binds a call to every parameter of the entry, defaults applied, by
    name (``inspect.Signature.bind`` raises on a call the entry would
    itself refuse, and costs more)."""

    def __init__(self, fn, skip_self: bool = False):
        params = list(inspect.signature(fn).parameters.values())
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


def _is_set(value) -> bool:
    if value is None or value is False:
        return False
    return not (type(value) is int and value == 0)


def _scaled_spec(value, items, m: int | None):
    """The spec of a tuple or list ``value`` whose ``items`` (indices) the
    entry declares multiples of the token count (``Entry.scaled``): each
    such item that is a whole multiple of ``m`` is a ``TokenMultiple``. One
    that is not (a fixed value a caller passes, or a call of no tokens,
    which tells no factor) stays as it is: a value of the signature."""
    spec = spec_of(value)
    if not isinstance(spec, SeqSpec) or not m:
        return spec
    specs = list(spec.items)
    for index in items:
        if -len(specs) <= index < len(specs):
            item = value[index]
            if type(item) is int and item > 0 and item % m == 0:
                specs[index] = TokenMultiple(item // m)
    return SeqSpec(spec.kind, tuple(specs))


def capture(name: str, entry, bound: dict, device: tuple, max_m: int) -> CallSignature:
    """The signature of a call of ``entry`` (``call_warm_up.Entry``, named
    ``name``) with arguments ``bound``."""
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
    stand_ins, normalize = dict(entry.stand_ins), dict(entry.normalize)
    declared_pads = dict(entry.pads)
    scaled: dict = {}
    for arg, index in entry.scaled:
        scaled.setdefault(arg, []).append(index)
    args = []
    for arg, value in bound.items():
        if arg in entry.opaque_when_set and _is_set(value):
            args.append((arg, Opaque(f"{arg} (set)")))
            continue
        if arg in stand_ins and value is not None:
            args.append((arg, StandIn(stand_ins[arg])))
            continue
        if arg in normalize:
            value = normalize[arg]
        if arg in scaled and isinstance(value, (tuple, list)):
            args.append((arg, _scaled_spec(value, scaled[arg], m)))
            continue
        token = None
        if (
            m is not None
            and (arg in tokens or arg in maybe)
            and isinstance(value, torch.Tensor)
        ):
            shape, lead = value.shape, 1
            if arg in flat and len(shape) > 2 and value.is_contiguous():
                shape, lead = _flat(shape), len(shape) - 1
            if arg in declared_pads:
                # The entry says how its callers pad it: nothing to guess.
                pad = declared_pads[arg]
                rows = -(-m // pad) * pad
                dim = 0 if len(shape) and shape[0] == rows else None
            else:
                dim, pad = token_dim(shape, m, arg in tokens)
            if dim is not None:
                token = (dim, pad, lead)
        args.append((arg, spec_of(value, token)))
    return CallSignature(name, entry.module, tuple(args), m, device, max_m)


# --- Remaking a call from its signature (the replay) -----------------------


def layout(spec: TensorSpec, m: int | None) -> tuple:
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
    if dataclasses.replace(known, **blank) != dataclasses.replace(spec, **blank):
        return False
    (shape, strides), (other, other_strides) = layout(known, m), layout(spec, m)
    # (The stride of a dimension of size 1 is no part of a layout.)
    return shape == other and all(
        a == b or size == 1 for a, b, size in zip(strides, other_strides, shape)
    )


def covers(known: CallSignature, signature: CallSignature) -> bool:
    """Whether the call ``signature`` was made of is one the replay of
    ``known`` makes: the same entry, device and arguments, each tensor as
    that replay lays it out at this M. (Two signatures of one caller differ
    where a call leaves open what follows M: an activation scale of as many
    rows as there are experts, at M experts; rows padded to 32, at M = 32.)"""
    if (known.entry, known.device, known.max_m) != (
        signature.entry,
        signature.device,
        signature.max_m,
    ):
        return False
    if signature.m is not None and signature.m > signature.max_m:
        if signature.m != known.m:
            return False  # past what the replay of ``known`` went up to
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


def resolve(target: str):
    """The object ``module:qualname`` names."""
    module, _, qualname = target.partition(":")
    obj = importlib.import_module(module)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


def _remake_tensor(spec: TensorSpec, m: int | None):
    import torch

    shape, stride = layout(spec, m)
    dtype = resolve(spec.dtype.replace(".", ":", 1))
    element = torch.empty((), dtype=dtype).element_size()
    # An address of the same alignment (a storage starts page-aligned).
    offset = 0
    if spec.align < ALIGN and spec.align % element == 0:
        offset = spec.align // element
    size = 0
    if all(s > 0 for s in shape):
        size = 1 + sum((s - 1) * st for s, st in zip(shape, stride))
    storage = torch.empty(offset + size, dtype=dtype, device=spec.device)
    tensor = storage.as_strided(shape, stride, offset)
    if spec.lead > 1:
        tensor = tensor.view(shape[0], *(1,) * (spec.lead - 1), shape[1])
    for key, value in spec.attrs:
        setattr(tensor, key, remake(value, m))
    return tensor


def remake(spec, m: int | None = None):
    """The value a spec stands for (a tensor: one without data, a FakeTensor
    under a dry run)."""
    if spec is None or isinstance(spec, (bool, str)):
        return spec
    if isinstance(spec, TensorSpec):
        return _remake_tensor(spec, m)
    if isinstance(spec, IntSpec):
        return spec.value
    if isinstance(spec, FloatSpec):
        return float(spec.text)
    if isinstance(spec, TorchSpec):
        import torch

        if spec.kind == "device":
            return torch.device(spec.name)
        return resolve(spec.name.replace(".", ":", 1))
    if isinstance(spec, EnumSpec):
        cls = resolve(spec.cls)
        return cls[spec.name] if spec.name is not None else cls(spec.value)
    if isinstance(spec, SeqSpec):
        items = [remake(v, m) for v in spec.items]
        return tuple(items) if spec.kind == "tuple" else items
    if isinstance(spec, DictSpec):
        return {k: remake(v, m) for k, v in spec.items}
    if isinstance(spec, StandIn):
        return resolve(spec.target)
    if isinstance(spec, TokenMultiple):
        if m is None:
            raise ValueError(f"{spec!r} in a call of no token count")
        return spec.factor * m
    if isinstance(spec, Opaque):
        raise Unreplayable(spec.type_name)
    raise ValueError(f"no value for {spec!r}")


def remake_call(signature: CallSignature, m: int | None) -> dict:
    """The keyword arguments of a call of the signature at M = ``m``."""
    return {name: remake(spec, m) for name, spec in signature.args}
