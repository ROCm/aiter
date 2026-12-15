# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The signature of an entry call (``call_warm_up``): every bound parameter
of the entry with the token count M left out, plus the device. Values are a
closed set of specs, written as JSON and remade by their own constructors; a
tensor keeps its shape (token dimension blanked), dtype, layout, address
alignment and the attributes in ``TENSOR_ATTRS``, never its data. Anything
else is ``Opaque`` and the call is not replayed."""

from __future__ import annotations

import dataclasses
import enum
import functools
import hashlib
import importlib
import inspect
import json
import math

FORMAT = 2  # of the JSON a signature is written as

# Attributes host code reads off a weight tensor to pick kernels.
TENSOR_ATTRS = (
    "is_shuffled",
    "gate_up_interleave",
    "aiter_shuffle_layout",
    "aiter_shuffle_is_guinterleave",
    "a8w4_gfx942_layout",
    "inter_real",
)

# Widest address alignment host code checks (``data_ptr() % 16``).
ALIGN = 16

# Row blocks callers pad a token argument to, tried first.
_PADS = (2, 32, 256)


class Unreplayable(Exception):
    """A call no signature can be made of, or a value no replay remakes."""


@dataclasses.dataclass(frozen=True)
class IntSpec:
    value: int

    def __repr__(self):
        return str(self.value)


@dataclasses.dataclass(frozen=True)
class FloatSpec:
    text: str  # repr: NaN equals itself, -0.0 is not 0.0

    def __repr__(self):
        return self.text


@dataclasses.dataclass(frozen=True)
class TorchSpec:
    kind: str  # "dtype" | "device"
    name: str

    def __repr__(self):
        return self.name


@dataclasses.dataclass(frozen=True)
class EnumSpec:
    cls: str  # module:qualname
    name: str | None  # an enum.Enum member
    value: int | None = None  # a pybind11 enum's

    def __repr__(self):
        return f"{self.cls.rpartition(':')[2]}.{self.name or self.value}"


@dataclasses.dataclass(frozen=True)
class SeqSpec:
    kind: str  # "tuple" | "list"
    items: tuple

    def __repr__(self):
        inner = ", ".join(map(repr, self.items))
        return f"({inner})" if self.kind == "tuple" else f"[{inner}]"


@dataclasses.dataclass(frozen=True)
class DictSpec:
    items: tuple  # ((key, spec), ...) sorted by key


@dataclasses.dataclass(frozen=True)
class Opaque:
    type_name: str


@dataclasses.dataclass(frozen=True)
class StandIn:
    """A caller's hook (``Entry.stand_ins``): the replay passes ``target``."""

    target: str


@dataclasses.dataclass(frozen=True)
class TokenMultiple:
    """An int that is ``factor * M`` (``Entry.scaled``)."""

    factor: int


@dataclasses.dataclass(frozen=True)
class TensorSpec:
    """A tensor without its data. ``shape`` has None at ``token_dim`` (M
    rounded up to ``token_pad``); ``strides`` has None for dense dimensions;
    ``order`` is innermost first; ``lead`` leading dims are flattened into
    the token dimension (``Entry.flat``)."""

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

    def __repr__(self):  # short, for logs
        m = "M" if self.token_pad == 1 else f"M^{self.token_pad}"
        shape = ",".join(m if s is None else str(s) for s in self.shape)
        attrs = f" {dict(self.attrs)}" if self.attrs else ""
        return f"Tensor[{shape}]({self.dtype}{attrs})"


_SPECS = {
    cls.__name__: cls
    for cls in (
        IntSpec,
        FloatSpec,
        TorchSpec,
        EnumSpec,
        SeqSpec,
        DictSpec,
        Opaque,
        StandIn,
        TokenMultiple,
        TensorSpec,
    )
}


def to_json(spec):
    if isinstance(spec, tuple):
        return [to_json(v) for v in spec]
    if dataclasses.is_dataclass(spec):
        data = {
            f.name: to_json(getattr(spec, f.name)) for f in dataclasses.fields(spec)
        }
        return {"_": type(spec).__name__, **data}
    return spec


def from_json(data):
    if isinstance(data, list):
        return tuple(from_json(v) for v in data)
    if isinstance(data, dict):
        data = dict(data)
        cls = _SPECS[data.pop("_")]
        return cls(**{k: from_json(v) for k, v in data.items()})
    return data


def _flat(shape) -> tuple:
    return (math.prod(shape[:-1]), shape[-1])


def token_dim(shape, m: int, must: bool) -> tuple:
    """(token dimension, padding) of a token argument, or (None, 1). A
    ``tokens`` argument (``must``) has M rows, or M rounded up to a power of
    two; a ``maybe_tokens`` one of 2+ dims has it when it has M rows."""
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
    extra = getattr(tensor, "__dict__", None) or {}
    attrs = tuple(
        (name, spec_of(extra[name])) for name in sorted(TENSOR_ATTRS) if name in extra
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
    # Innermost first; size-1 dims (other than the token dim) have no stride
    # of their own and go outermost. At one token the token dim is taken as
    # the outer dimension, strided only past the extent of those inside it.
    fixed_one = [shape[d] == 1 and d != dim for d in range(len(shape))]
    one_token = dim is not None and shape[dim] == 1
    order = sorted(
        range(len(shape)),
        key=lambda d: (fixed_one[d], one_token and d == dim, stride[d], shape[d], -d),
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
    """``value`` as the signature holds it; ``token`` is a tensor's (token
    dimension, padding, leading dimensions)."""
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
    if hasattr(cls, "__members__") and hasattr(value, "value"):  # pybind11 enum
        return EnumSpec(_qualified(cls), None, int(value.value))
    if cls.__module__ == "numpy" and hasattr(value, "item") and not value.shape:
        return spec_of(value.item())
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


@dataclasses.dataclass(frozen=True)
class CallSignature:
    """An entry call: bound argument specs, the captured M (where the replay
    starts; not part of the digest unless past ``max_m``), the device."""

    entry: str
    module: str
    args: tuple
    m: int | None
    device: tuple
    max_m: int

    def key(self) -> tuple:
        # A call past max_m is replayed at its own M: a signature of its own.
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
    def from_json(cls, data: dict) -> CallSignature:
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
        data["m"] = self.key()[-1]
        text = json.dumps(data, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()[:24]

    def digest(self) -> str:
        return self._digest

    def describe(self) -> str:
        args = ", ".join(f"{name}={value!r}" for name, value in self.args)
        device = ", ".join(f"{k}={v}" for k, v in self.device)
        return f"{self.entry}({args}) [M={self.m}; {device}]"


class Binder:
    """Binds a call to every parameter of the entry by name, defaults
    applied (cheaper than ``inspect.Signature.bind``)."""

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
    """Items of ``value`` at ``items`` that are whole multiples of ``m``
    become ``TokenMultiple``."""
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
    """The signature of a call of ``entry`` with arguments ``bound``."""
    import torch

    tokens, maybe, flat = entry.tokens, entry.maybe_tokens, entry.flat
    m = source = None
    for arg in tokens:
        value = bound.get(arg)
        if isinstance(value, torch.Tensor) and value.dim():
            shape = value.shape
            m = int(
                math.prod(shape[:-1]) if arg in flat and len(shape) > 2 else shape[0]
            )
            source = arg
            break
    if m == 0:
        # Nothing to warm up (e.g. an idle data-parallel rank's step), and
        # sizes derived from M would be captured as fixed values.
        raise Unreplayable("a call with no tokens")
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
                pad = declared_pads[arg]
                rows = -(-m // pad) * pad
                dim = 0 if len(shape) and shape[0] == rows else None
            else:
                dim, pad = token_dim(shape, m, arg in tokens)
            if dim is not None and m == 1 and arg != source and value.numel() == 1:
                # One token and one element: a per-token value (a scale per
                # row) or a per-tensor one, which the replay would remake
                # with M rows at every M. The call M comes from (``source``)
                # has a token dimension by definition.
                raise Unreplayable(
                    f"{arg} has one element at M=1 (per token or per tensor); "
                    f"warmed up at a call of more tokens"
                )
            if dim is not None:
                token = (dim, pad, lead)
        args.append((arg, spec_of(value, token)))
    return CallSignature(name, entry.module, tuple(args), m, device, max_m)


def layout(spec: TensorSpec, m: int | None) -> tuple:
    """(shape, strides) of the tensor of ``spec`` at M = ``m``."""
    shape = list(spec.shape)
    if spec.token_dim is not None:
        shape[spec.token_dim] = -(-m // spec.token_pad) * spec.token_pad
    stride = [0] * len(shape)
    extent = 1
    for d in spec.order:
        stride[d] = extent if spec.strides[d] is None else spec.strides[d]
        extent = stride[d] * shape[d]
    return tuple(shape), tuple(stride)


def _same_tensor(known: TensorSpec, spec: TensorSpec, m: int) -> bool:
    if known == spec:
        return True
    blank = {"shape": (), "strides": (), "order": (), "token_dim": None, "token_pad": 1}
    if dataclasses.replace(known, **blank) != dataclasses.replace(spec, **blank):
        return False
    (shape, strides), (other, other_strides) = layout(known, m), layout(spec, m)
    # (The stride of a dimension of size 1 is no part of a layout.)
    return shape == other and all(
        a == b or size == 1 for a, b, size in zip(strides, other_strides, shape)
    )


def covers(known: CallSignature, signature: CallSignature) -> bool:
    """Whether the replay of ``known`` makes the call of ``signature``."""
    if (known.entry, known.device, known.max_m) != (
        signature.entry,
        signature.device,
        signature.max_m,
    ):
        return False
    if (
        signature.m is not None
        and signature.m > signature.max_m
        and signature.m != known.m
    ):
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
    offset = 0  # reproduce the address alignment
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
    """The value a spec stands for (a tensor: one without data)."""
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
