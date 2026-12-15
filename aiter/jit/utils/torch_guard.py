# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
import importlib
import sys
import types
from collections.abc import Callable
from typing import Any, NamedTuple, Union, get_args, get_origin

from packaging import version
from packaging.version import Version

try:
    import torch as _torch
except ImportError:  # documentation builds import this module without torch
    _torch = None

aiter_lib = None
_host_scalar_ops_real = False


def run_host_scalar_ops_for_real(enabled: bool) -> bool:
    """Make scalar-returning custom ops run their implementation instead of
    dispatching, so they still answer under FakeTensorMode, whose fakes carry no
    value. Returns the previous setting."""
    global _host_scalar_ops_real
    previous = _host_scalar_ops_real
    _host_scalar_ops_real = enabled
    return previous


_python_ops_real = False


def run_python_ops_for_real(enabled: bool) -> bool:
    """Make ops with a Python body (not bound C++ functions) run that body
    instead of dispatching, so under FakeTensorMode the host code picking and
    launching kernels runs while the C++ ops it calls still dispatch to their
    fakes. Returns the previous setting."""
    global _python_ops_real
    previous = _python_ops_real
    _python_ops_real = enabled
    return previous


_eager_direct = True


def call_eager_bodies_directly(enabled: bool) -> bool:
    """Let ops registered with ``direct_eager=True`` run their body without the
    torch.ops dispatch on a plain eager call (on by default). Returns the
    previous setting; tests turn it off to compare with the dispatch."""
    global _eager_direct
    previous = _eager_direct
    # core.py imports this file as the top-level module torch_guard and the op
    # modules import aiter.jit.utils.torch_guard: two module objects, each
    # with its own switch, and compile_ops registers through the first.
    for name in ("torch_guard", "aiter.jit.utils.torch_guard"):
        module = sys.modules.get(name)
        if module is not None:
            module._eager_direct = enabled
    _eager_direct = enabled
    return previous


def is_torch_equal_or_newer(target: str) -> bool:
    """Check if the installed torch version is >= the target version.

    Args:
        target: a version string, like "2.6.0".

    Returns:
        Whether the condition meets.
    """
    import torch

    try:
        return _is_torch_equal_or_newer(str(torch.__version__), target)
    except Exception:  # noqa: BLE001
        # Fallback to PKG-INFO to load the package info, needed by the doc gen.
        return Version(importlib.metadata.version("torch")) >= Version(target)


# Helper function used in testing.
def _is_torch_equal_or_newer(torch_version: str, target: str) -> bool:
    torch_version = version.parse(torch_version)
    return torch_version >= version.parse(target)


MANUAL_SCHEMA_OPS = [
    "register_graph_buffers",
    "module_moe_ck2stages",
    "mha_fwd",
    "fmha_v3_fwd",
    "mha_varlen_fwd",
    "mha_bwd",
    "fmha_v3_bwd",
    "mha_varlen_bwd",
    "fmha_v3_varlen_bwd",
    "fmha_v3_varlen_fwd",
    "mha_batch_prefill",
    "_hipb_findallsols",
    "_rocb_findallsols",
    "_ActivationType",
    "_QuantType",
    "init_custom_ar",
    "greedy_sample",
    "random_sample",
    "mixed_sample",
    "exponential",
]


NONE_WRAPPED_OP = [
    # "hipb_create_extension",
    # "hipb_destroy_extension",
    "getHipblasltKernelName",
    # "rocb_create_extension",
    # "rocb_destroy_extension",
    "get_graph_buffer_ipc_meta",
    "_ActivationType",
    "_QuantType",
    "_MlaVersion",
    "_MxScaleRoundMode",
    "_MxDtype",
    # "dispose",
    # "meta_size",
    # "get_padded_m",
    "compile_mha_fwd",
    "compile_mha_bwd",
    "init_custom_qr",
    "qr_max_size",
    "qr_destroy",
    "qr_open_handles",
    "qr_get_handle",
    "qr_uses_pull_q4",
    # These take pybind aiter_tensor_t, not torch.Tensor -- incompatible with torch.compile
    "all_reduce",
    "reduce_scatter",
    "all_gather_reg",
    "all_gather_unreg",
    "fused_allreduce_rmsnorm",
    "fused_allreduce_rmsnorm_quant",
    "fused_qknorm_allreduce",
    # Host-only route queries also return their real layout under fake dispatch.
    "_h64_tail_plan_field",
    "_wide_decode_geometry",
    "_wide_decode_min_rows",
    "get_mla_decode_head_plan_v1",
    "mla_metadata_cluster_multiplier_v1",
    "mla_reduce_v1_supports",
    # Bound once per NVFP4 MoE JIT module (one torch op name for many modules)
    "_moe_nvfp4_cfg_index",
    "_moe_nvfp4_cfg_field",
    "_moe_nvfp4_cfg_fits",
    "_moe_nvfp4_gemm",
]


def generate_schema(func, mutates_args: list[str] | str = "unknown") -> str:
    import inspect

    import torch

    sig = inspect.signature(func)
    parameters = []
    for idx, (name, param) in enumerate(sig.parameters.items()):
        param_type = param.annotation
        flag = True
        is_mutates = True
        if mutates_args != "unknown" and name not in mutates_args:
            is_mutates = False

        if param_type is torch.Tensor:
            if is_mutates:
                type_str = f"Tensor(a{idx}!)"
            else:
                type_str = "Tensor"
        # Runtime comparison values, not annotations. Both spellings compare
        # equal (Optional[T] == T | None), so either side may be written either way.
        elif (
            param_type == (torch.Tensor | None)
            or get_origin(param_type) in (Union, types.UnionType)
            and (torch.Tensor in get_args(param_type))
        ):
            if is_mutates:
                type_str = f"Tensor(a{idx}!)?"
            else:
                type_str = "Tensor?"
        elif param_type in (torch.SymInt, int):
            type_str = "SymInt"
        elif param_type == (int | None):
            type_str = "SymInt?"
        elif param_type in (float, bool, str):
            type_str = param_type.__name__
        elif param_type == (torch.Generator | None):
            type_str = "Generator?"
        elif (
            get_origin(param_type) in (list, list)
            and get_args(param_type)[0] is torch.Tensor
        ):
            if is_mutates:
                type_str = f"Tensor(a{idx}!)[]"
            else:
                type_str = "Tensor[]"
        elif get_origin(param_type) in (list, list) and get_args(param_type)[0] is int:
            type_str = "int[]"
        elif param_type == (torch.dtype | None):
            type_str = "ScalarType?"
        else:
            type_str = "*"
            flag = False
        if flag:
            param_str = f"{type_str} {name}"

            if param.default != inspect.Parameter.empty:
                if param.default is None:
                    param_str += "=None"
                else:
                    param_str += f"={param.default}"
        else:
            param_str = f"{type_str} "

        parameters.append(param_str)
    return_annotation = sig.return_annotation
    return_type = ""
    if return_annotation is type(None) or return_annotation is None:
        return_type = "()"
    elif return_annotation is torch.Tensor:
        return_type = "Tensor"
    elif (
        get_origin(return_annotation) is list and get_args(return_annotation)[0] is int
    ):
        return_type = "int[]"
    elif return_annotation is int:
        return_type = "int"
    elif return_annotation is float:
        return_type = "float"
    elif return_annotation is bool:
        return_type = "bool"
    elif (
        get_origin(return_annotation) is list
        and get_args(return_annotation)[0] is torch.Tensor
    ):
        return_type = "Tensor[]"
    elif get_origin(return_annotation) is tuple:
        args = get_args(return_annotation)
        type_strings = []
        for arg in args:
            if arg is torch.Tensor:
                type_strings.append("Tensor")
            elif arg is int:
                type_strings.append("int")
            elif arg is float:
                type_strings.append("float")
            elif arg is bool:
                type_strings.append("bool")
        return_type = f"({', '.join(type_strings)})"
    else:
        return_type = "Any"

    schema = f"({', '.join(parameters)}) -> {return_type}"

    return schema


# Tensor types whose ops dispatch only as a plain tensor's would: torch.Tensor and
# subclasses that leave __torch_dispatch__ alone. Filled in as types are seen.
_plain_tensor_types: dict[type, bool] = {}


def _plain_tensor_type(cls: type) -> bool:
    ok = _plain_tensor_types.get(cls)
    if ok is None:
        ok = issubclass(cls, _torch.Tensor) and (
            cls.__torch_dispatch__ is _torch.Tensor.__torch_dispatch__
        )
        _plain_tensor_types[cls] = ok
    return ok


def plain_eager(tensors: tuple) -> bool:
    """Whether dispatching a call on ``tensors`` (None entries ignored) would
    hand them to the op's own body: no dispatch mode, torch-function mode,
    functorch transform or jit trace is active, every tensor is a plain one on
    a CPU or GPU device (a meta tensor goes to the op's fake), and autograd
    would record nothing. A subclass that overrides only ``__torch_function__``
    is caught by ``_has_torch_function``. Math bits and layouts are not read:
    a neg or conj view, or a sparse, quantized or nested tensor, reaches the
    body as it is, where the dispatch would resolve or reject it; checking
    them costs more per tensor than the dispatch it saves."""
    C = _torch._C
    if (
        C._len_torch_dispatch_stack()
        or C._are_functorch_transforms_active()
        or C._is_tracing()
        or C._has_torch_function(tensors)
    ):
        return False
    known = _plain_tensor_types.get
    grad = C.is_grad_enabled()
    for t in tensors:
        if t is None:
            continue
        if not (known(type(t)) or _plain_tensor_type(type(t))):
            return False
        if not (t.is_cuda or t.is_cpu) or (grad and t.requires_grad):
            return False
    return True


class EagerArgs(NamedTuple):
    """How a registered op's schema treats its arguments, for a caller that
    runs the op's body (``_eager_body``) directly instead of dispatching.

    Dispatch converts some scalars before the body sees them: an int for a
    float parameter arrives as a float, an ``IntEnum`` or a bool for an int as
    an int, an int for a bool as a bool, a one-element tensor as a number, and
    a float for an int is rejected. ``exact`` holds, for each scalar
    parameter, the types that arrive unchanged.
    """

    name: str  # "aiter::<op>", the name the dispatcher profiles the op under
    tensors: tuple[str, ...]  # tensor parameters, in signature order
    scalars: tuple[str, ...]  # all other parameters, in signature order
    exact: tuple[frozenset[type], ...]
    defaults: tuple  # what the body uses for an omitted scalar
    params: tuple[str, ...]  # every parameter, in signature order
    fill: tuple  # every parameter's default, _REQUIRED where it has none
    index: dict[str, int]  # parameter name -> position
    npos: int  # parameters that are not keyword-only, which come first
    tensor_at: tuple[int, ...]  # positions of the tensor parameters
    scalar_at: tuple[int, ...]  # positions of the scalars, as in exact
    kwonly_at: tuple[int, ...]  # positions of the keyword-only parameters
    bind: Callable[[tuple, dict], tuple | None]  # plain_call, schema facts bound
    # plain_call written out for this op (see _fast_binder), or None
    fast: Callable[..., tuple | bool | None] | None = None

    def exact_scalars(self, kwargs: dict) -> bool:
        """Whether every scalar of a call with keyword arguments ``kwargs``
        reaches the body as the op would pass it."""
        return all(
            map(
                frozenset.__contains__,
                self.exact,
                map(type, map(kwargs.get, self.scalars, self.defaults)),
            )
        )

    def plain_call(self, args: tuple, kwargs: dict) -> tuple | None:
        """``(args, kwargs, values)`` for a body run in place of dispatching
        ``op(*args, **kwargs)``, or None when the call has to dispatch.

        Dispatch binds the call to the schema and hands the body the
        parameters that are not keyword-only as positional arguments, up to
        the last one that differs from its default, and the keyword-only ones
        that differ from their default as keywords; ``args`` and ``kwargs``
        are those. ``values`` holds every parameter's value in schema order,
        defaults filled in, as the dispatcher records the call. A call the
        schema rejects (an unknown or repeated name, too many or missing
        arguments, None for a tensor that is not optional), a scalar dispatch
        would convert, or tensors `plain_eager` refuses have to dispatch."""
        return self.bind(args, kwargs)


def _binder(
    params, fill, index, npos, tensor_at, required_at, scalar_at, exact, kwonly_at
):
    """``EagerArgs.plain_call`` for one op, its schema facts bound as locals.
    The wrapper runs it on the calls ``_fast_binder``'s function leaves to it."""
    # Positional parameters before the first default, which dispatch never
    # leaves out; every positional parameter from there on has a default.
    nreq = next((i for i in range(npos) if fill[i] is not _REQUIRED), npos)

    def bind(args: tuple, kwargs: dict) -> tuple | None:
        n = len(args)
        if n > npos:
            return None
        if kwargs:
            values = [*args, *fill[n:]]
            for name, value in kwargs.items():
                i = index.get(name, -1)
                if i < n:  # not a parameter, or given positionally as well
                    return None
                values[i] = value
            p = npos
        else:
            values = args + fill[n:]
            p = n  # the rest are the defaults themselves
        for i in required_at:
            if values[i] is None:
                return None
        if not plain_eager(tuple(map(values.__getitem__, tensor_at))):
            return None
        if not all(
            map(
                frozenset.__contains__,
                exact,
                map(type, map(values.__getitem__, scalar_at)),
            )
        ):
            return None
        while p > nreq:
            v, d = values[p - 1], fill[p - 1]
            if v is not d and (d is None or type(v) is not type(d) or v != d):
                break
            p -= 1
        body_kwargs = {}
        for i in kwonly_at:
            v, d = values[i], fill[i]
            if v is not d and (
                d is _REQUIRED or d is None or type(v) is not type(d) or v != d
            ):
                body_kwargs[params[i]] = v
        body_args = args if p == n and not kwargs else tuple(values[:p])
        return body_args, body_kwargs, values

    return bind


def _fast_binder(
    params, fill, npos, tensor_at, required_at, scalar_at, exact, kwonly_at
):
    """``EagerArgs.plain_call`` written out for one op: a function with the
    op's parameters, so that Python binds the call, and whose checks read each
    parameter once instead of looping over tables. Called as the op is, it
    returns what plain_call returns for the call, False for a call plain_call
    would dispatch, and None to leave the call to plain_call: one with a
    tensor of a type not yet known to be plain. A call Python cannot bind
    raises TypeError, which leaves it to plain_call as well. None in place of
    the function when a scalar has no exact type, so that plain_call
    dispatches every call, or when a parameter name could clash with the
    function's own names."""
    if not all(exact) or any(name.startswith("_fb_") for name in params):
        return None
    C = _torch._C
    ns = {
        "_fb_stack": C._len_torch_dispatch_stack,
        "_fb_functorch": C._are_functorch_transforms_active,
        "_fb_tracing": C._is_tracing,
        "_fb_function": C._has_torch_function,
        "_fb_grad": C.is_grad_enabled,
        "_fb_known": _plain_tensor_types.get,
        "_fb_type": type,
    }
    exact_at = dict(zip(scalar_at, exact))

    def differs(i):
        """Source of plain_call's test that parameter ``i`` is not at its
        default, given its type has passed the exact check."""
        v, d = params[i], fill[i]
        if d is None:
            return f"{v} is not None"
        if exact_at.get(i) == {type(d)}:
            return f"{v} is not _fb_d{i} and {v} != _fb_d{i}"
        ns[f"_fb_c{i}"] = type(d)
        return (
            f"{v} is not _fb_d{i} and "
            f"(_fb_type({v}) is not _fb_c{i} or {v} != _fb_d{i})"
        )

    def items(names):
        return "".join(f"{name}, " for name in names)

    signature = []
    for i, name in enumerate(params):
        if i == npos:
            signature.append("*")
        if fill[i] is _REQUIRED:
            signature.append(name)
        else:
            ns[f"_fb_d{i}"] = fill[i]
            signature.append(f"{name}=_fb_d{i}")
    src = [
        f"def bind({', '.join(signature)}):",
        "    if (",
        "        _fb_stack()",
        "        or _fb_functorch()",
        "        or _fb_tracing()",
        f"        or _fb_function(({items(params[i] for i in tensor_at)}))",
        "    ):",
        "        return False",
        "    _fb_g = _fb_grad()",
    ]
    for i in tensor_at:
        t = params[i]
        pad = "    "
        if i in required_at:
            src += [f"    if {t} is None:", "        return False"]
        else:
            src.append(f"    if {t} is not None:")
            pad = "        "
        src += [
            f"{pad}if not _fb_known(_fb_type({t})):",
            f"{pad}    return None",
            f"{pad}if not ({t}.is_cuda or {t}.is_cpu):",
            f"{pad}    return False",
            f"{pad}if _fb_g and {t}.requires_grad:",
            f"{pad}    return False",
        ]
    for i, allowed in exact_at.items():
        v = params[i]
        ns[f"_fb_t{i}"] = allowed - {type(None)}
        test = f"_fb_type({v}) not in _fb_t{i}"
        if len(ns[f"_fb_t{i}"]) == 1:
            (ns[f"_fb_t{i}"],) = ns[f"_fb_t{i}"]
            test = f"_fb_type({v}) is not _fb_t{i}"
        if type(None) in allowed:
            test = f"{v} is not None and {test}"
        src += [f"    if {test}:", "        return False"]
    kw = "{}"
    if kwonly_at:
        kw = "_fb_kw"
        src.append("    _fb_kw = {}")
        for i in kwonly_at:
            store = f"        _fb_kw[{params[i]!r}] = {params[i]}"
            if fill[i] is _REQUIRED:
                src.append(store[4:])
            else:
                src += [f"    if {differs(i)}:", store]
    src.append(f"    _fb_v = ({items(params)})")
    nreq = next((i for i in range(npos) if fill[i] is not _REQUIRED), npos)
    for p in range(npos, nreq, -1):
        src += [
            f"    if {differs(p - 1)}:",
            f"        return ({items(params[:p])}), {kw}, _fb_v",
        ]
    src.append(f"    return ({items(params[:nreq])}), {kw}, _fb_v")
    exec("\n".join(src), ns)  # noqa: S102 - source is generated from the op's signature
    return ns["bind"]


# Default of a parameter that has none. It is no tensor and its type is in no
# `exact` set, so a call that leaves such a parameter out dispatches, which
# rejects it.
_REQUIRED = object()

# torch's _RecordFunctionFast if it takes inputs, False if not; None until the
# first profiled direct call looks.
_record_op = None


def _op_scope(name: str, values) -> Any:
    """A profiler scope for a direct call of the op ``name`` whose parameters
    are ``values``: an op event with those inputs, as the dispatcher records
    it (input shapes under ``record_shapes``), with the keyword input
    ``direct_eager``. Where torch cannot record inputs, a user annotation."""
    global _record_op
    if _record_op is None:
        fast = getattr(_torch._C._profiler, "_RecordFunctionFast", None)
        try:
            fast(name, (), {})
            _record_op = fast
        except TypeError:
            _record_op = False
    if _record_op:
        return _record_op(name, tuple(values), {"direct_eager": True})
    return _torch.autograd.profiler.record_function(name)


def _eager_args(schema, sig, fast: bool = False) -> EagerArgs | None:
    """``EagerArgs`` of an op registered with ``schema`` for a body with
    signature ``sig``, with the generated bind only when ``fast`` (an op that
    opts in: generating it costs about a millisecond per op at import). None
    when a parameter is missing from the schema, or when torch does not expose
    the real argument types (without them a ScalarType parameter reads as an
    int)."""
    exact_of_kind = {
        "FloatType": frozenset((float,)),
        "IntType": frozenset((int,)),
        "SymIntType": frozenset((int,)),
        "BoolType": frozenset((bool,)),
        "StringType": frozenset((str,)),
        "ScalarTypeType": frozenset((_torch.dtype,)),
    }
    arguments = {argument.name: argument for argument in schema.arguments}
    tensors, scalars, exact, defaults = [], [], [], []
    fill, tensor_at, required_at, scalar_at, kwonly_at = [], [], [], [], []
    npos = 0
    for i, (name, param) in enumerate(sig.parameters.items()):
        argument = arguments.get(name)
        real_type = getattr(argument, "real_type", None)
        if real_type is None:
            return None
        default = _REQUIRED if param.default is param.empty else param.default
        fill.append(default)
        if argument.kwarg_only:
            kwonly_at.append(i)
        else:
            npos = i + 1
        optional = real_type.kind() == "OptionalType"
        base = real_type.getElementType() if optional else real_type
        if base.kind() == "TensorType":
            tensors.append(name)
            tensor_at.append(i)
            if not optional:
                required_at.append(i)
            continue
        types = exact_of_kind.get(base.kind(), frozenset())
        scalars.append(name)
        scalar_at.append(i)
        exact.append(types | {type(None)} if optional else types)
        defaults.append(default)
    params = tuple(sig.parameters)
    index = {name: i for i, name in enumerate(params)}
    fill, exact = tuple(fill), tuple(exact)
    tensor_at, required_at = tuple(tensor_at), tuple(required_at)
    scalar_at, kwonly_at = tuple(scalar_at), tuple(kwonly_at)
    facts = (npos, tensor_at, required_at, scalar_at, exact, kwonly_at)
    return EagerArgs(
        schema.name,
        tuple(tensors),
        tuple(scalars),
        exact,
        tuple(defaults),
        params,
        fill,
        index,
        npos,
        tensor_at,
        scalar_at,
        kwonly_at,
        _binder(params, fill, index, *facts),
        _fast_binder(params, fill, *facts) if fast else None,
    )


def torch_compile_guard(
    mutates_args: list[str] | str = "unknown",
    device: str = "cpu",
    calling_func_: Callable[..., Any] | None = None,
    gen_fake: Callable[..., Any] | None = None,
    direct_eager: bool = False,
):
    """Register ``func`` as the custom op ``aiter::<name>`` and return a
    wrapper that dispatches to it, so ``torch.compile`` records one opaque op.

    With ``direct_eager``, the wrapper calls ``func`` itself, without the
    dispatch, when nothing is compiling and ``EagerArgs.plain_call`` shows the
    dispatch would hand ``func`` the call's arguments unchanged; ``func`` then
    gets them bound as the dispatch binds them. A profiler records the call
    as the op with its inputs, marked ``direct_eager``. The ops registered
    here have no autograd formula and their dispatch bumps no version
    counter, so the direct call leaves out nothing else. Opt in only an op
    whose callers pass dense tensors without neg or conj bits, which
    ``plain_eager`` does not check. ``call_eager_bodies_directly`` turns it
    off.
    """

    def decorator(func):
        # In core.py, we calling wrapper, but actually we need use aiter.op func
        calling_func = calling_func_ if calling_func_ is not None else func

        def _as_public(wrapped):
            """Report the op's own signature rather than the wrapper's.

            Every wrapper here takes (*args, **kwargs), so without this
            inspect.signature() of a guarded op shows no parameter names and no
            defaults. Anything reading the public surface needs them -- the
            kernel provider interface captures the signature as the op contract.
            """

            wrapped.__wrapped__ = calling_func
            return wrapped

        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)

        try:
            import inspect

            import torch
            from torch.library import Library  # noqa: F401  availability probe
        except ImportError:
            return _as_public(wrapper)

        if calling_func.__name__ in NONE_WRAPPED_OP:
            return _as_public(wrapper)

        def wrapper_register(calling_func):
            import inspect

            import torch
            import torch.library
            from torch.library import Library

            global aiter_lib
            aiter_lib = Library("aiter", "FRAGMENT") if aiter_lib is None else aiter_lib
            schema = ""
            if calling_func.__name__ in MANUAL_SCHEMA_OPS:
                schema = generate_schema(calling_func, mutates_args)
            else:
                sig = inspect.signature(calling_func)
                if hasattr(torch.library, "infer_schema"):
                    schema = torch.library.infer_schema(
                        calling_func, mutates_args=mutates_args
                    )
                else:
                    # for pytorch 2.4
                    import torch._custom_op.impl

                    # torch 2.4 not support mutates "unknown" for inplace all param
                    if mutates_args == "unknown":
                        mutates_args_custom = []

                        for param_name, param in sig.parameters.items():
                            if param.annotation == torch.Tensor:
                                mutates_args_custom.append(param_name)
                    else:
                        mutates_args_custom = mutates_args

                    schema = torch._custom_op.impl.infer_schema(
                        calling_func, mutates_args_custom
                    )
            return schema

        schema = wrapper_register(calling_func)

        sig = inspect.signature(calling_func)
        input_is_tensor = False
        parameters = list(sig.parameters.values())

        if parameters:
            first_param = parameters[0]
            if (
                first_param.annotation is not inspect.Parameter.empty
                and first_param.annotation is torch.Tensor
            ):
                input_is_tensor = True

        input_part, output_part = schema.split("->", 1)
        if input_is_tensor:
            new_input = input_part
        else:
            if not sig.parameters:
                new_input = "(Tensor dummy)"
            else:
                new_input = "(Tensor dummy, " + input_part[1:]

        return_non_tensor = False
        return_annotation = sig.return_annotation
        if return_annotation in [int, bool, float]:
            output_part = "(Tensor, " + output_part + ")"
            return_non_tensor = True

        schema = f"{new_input} -> {output_part}".strip()

        loadName = calling_func.__name__
        # A bound C++ function arrives through calling_func_; its func is a stub.
        python_body = calling_func_ is None
        # EagerArgs of an op registered here with direct_eager, its bind and
        # its fast bind.
        direct = bind = fast = None

        def wrapper_custom(*args, **kwargs):
            if python_body and _python_ops_real:
                return func(*args, **kwargs)
            if bind is not None and not torch.compiler.is_compiling() and _eager_direct:
                call = None
                if fast is not None:
                    try:
                        call = fast(*args, **kwargs)
                    except TypeError:  # a call that does not bind: bind decides
                        pass
                if call is None:
                    call = bind(args, kwargs)
                if call:
                    body_args, body_kwargs, values = call
                    if not torch.autograd._profiler_enabled():
                        return func(*body_args, **body_kwargs)
                    if not input_is_tensor:
                        values = (torch.empty(1, device=device), *values)
                    with _op_scope(direct.name, values):
                        return func(*body_args, **body_kwargs)
            result = (
                getattr(torch.ops.aiter, f"{loadName}")(*args, **kwargs)
                if input_is_tensor
                else getattr(torch.ops.aiter, f"{loadName}")(
                    torch.empty(1, device=device), *args, **kwargs
                )
            )
            return result[1] if return_non_tensor else result

        if return_non_tensor:
            dispatch_custom = wrapper_custom

            def wrapper_custom(*args, **kwargs):
                if _host_scalar_ops_real:
                    return func(*args, **kwargs)
                return dispatch_custom(*args, **kwargs)

        if hasattr(torch.ops.aiter, loadName):
            return _as_public(wrapper_custom)

        def abstract_impl(*args, **kwargs):
            if gen_fake is not None:
                if return_non_tensor:
                    return torch.empty(1, device=device), gen_fake(*args, **kwargs)
                else:
                    return gen_fake(*args, **kwargs)
            if return_non_tensor:
                return torch.empty(1, device=device), calling_func(*args, **kwargs)
            return calling_func(*args, **kwargs)

        def outer_wrapper(*args, **kwargs):
            return (
                wrapper(*args, **kwargs)
                if not return_non_tensor
                else (torch.empty(1, device=device), wrapper(*args, **kwargs))
            )

        def abstract_impl_dummy(dummy, *args, **kwargs):
            if gen_fake is not None:
                if return_non_tensor:
                    return torch.empty(1, device=device), gen_fake(*args, **kwargs)
                else:
                    return gen_fake(*args, **kwargs)
            if return_non_tensor:
                return torch.empty(1, device=device), calling_func(*args, **kwargs)
            return calling_func(*args, **kwargs)

        def outer_wrapper_dummy(dummy, *args, **kwargs):
            return (
                wrapper(*args, **kwargs)
                if not return_non_tensor
                else (torch.empty(1, device=device), wrapper(*args, **kwargs))
            )

        custom_func = outer_wrapper
        fake_func = abstract_impl
        if not input_is_tensor:
            custom_func = outer_wrapper_dummy
            fake_func = abstract_impl_dummy

        if not hasattr(torch.ops.aiter, calling_func.__name__):
            if is_torch_equal_or_newer("2.8.0"):
                tags = ()
            else:
                tags = (torch.Tag.needs_fixed_stride_order,)
            # no ns prefix: aiter_lib adds it (torch>=2.13 won't strip dup)
            op_schema = f"{loadName}" + schema
            aiter_lib.define(op_schema, tags=tags)
            aiter_lib.impl(f"{loadName}", custom_func, dispatch_key="CUDA")
            aiter_lib.impl(f"{loadName}", custom_func, dispatch_key="CPU")
            aiter_lib._register_fake(f"{loadName}", fake_func)
            # The op dispatches to this very body, so a caller already running
            # inside another aiter custom op may call it directly and skip the
            # second torch.ops dispatch, and another caller may where
            # _eager_args shows the dispatch would pass the same arguments. Set
            # only when this decorator registered the op: a pre-existing
            # registration may run a different body.
            wrapper_custom._eager_body = func
            wrapper_custom._eager_args = _eager_args(
                getattr(torch.ops.aiter, loadName).default._schema, sig, direct_eager
            )
            if direct_eager and wrapper_custom._eager_args is not None:
                direct = wrapper_custom._eager_args
                bind, fast = direct.bind, direct.fast

        return _as_public(wrapper_custom)

    return decorator
