# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
import importlib
import types
from collections.abc import Callable
from typing import Any, Union, get_args, get_origin

from packaging import version
from packaging.version import Version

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


def torch_compile_guard(
    mutates_args: list[str] | str = "unknown",
    device: str = "cpu",
    calling_func_: Callable[..., Any] | None = None,
    gen_fake: Callable[..., Any] | None = None,
):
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
                schema = generate_schema(calling_func)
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

        # Keep the existing dummy-Tensor schema, including for saved graphs.
        # Only our own implementation is known to ignore this argument. An
        # external registration may inspect it and must keep the old path.
        reuse_dispatch_tensor = False
        dispatch_tensor_index = None
        dispatch_tensor_name = None
        if not input_is_tensor and not return_non_tensor and device in ("cpu", "cuda"):
            positional_index = 0
            for param in parameters:
                positional = param.kind in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
                if (
                    param.annotation is torch.Tensor
                    and param.default is inspect.Parameter.empty
                    and param.kind
                    not in (
                        inspect.Parameter.VAR_POSITIONAL,
                        inspect.Parameter.VAR_KEYWORD,
                    )
                ):
                    dispatch_tensor_index = positional_index if positional else None
                    dispatch_tensor_name = param.name
                    break
                if positional:
                    positional_index += 1

        def wrapper_custom(*args, **kwargs):
            if python_body and _python_ops_real:
                return func(*args, **kwargs)
            dummy = None
            if not input_is_tensor:
                if reuse_dispatch_tensor:
                    tensor = (
                        args[dispatch_tensor_index]
                        if dispatch_tensor_index is not None
                        and len(args) > dispatch_tensor_index
                        else kwargs.get(dispatch_tensor_name)
                    )
                    if (
                        type(tensor) is torch.Tensor
                        and not tensor.requires_grad
                        and tensor.device.type == device
                    ):
                        dummy = tensor
                if dummy is None:
                    dummy = torch.empty(1, device=device)
            result = (
                getattr(torch.ops.aiter, f"{loadName}")(*args, **kwargs)
                if input_is_tensor
                else getattr(torch.ops.aiter, f"{loadName}")(dummy, *args, **kwargs)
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
            # second torch.ops dispatch. Set only when this decorator registered
            # the op: a pre-existing registration may run a different body.
            wrapper_custom._eager_body = func
            reuse_dispatch_tensor = dispatch_tensor_name is not None

        return _as_public(wrapper_custom)

    return decorator
