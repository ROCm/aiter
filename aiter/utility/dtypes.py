# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
import argparse
import os

import torch

from .aiter_types import aiter_dtypes, aiter_tensor_t

defaultDtypes = {
    "gfx942": {"fp8": torch.float8_e4m3fnuz},
    "gfx950": {"fp8": torch.float8_e4m3fn},
    "gfx1100": {"fp8": torch.float8_e4m3fn},
    "gfx1101": {"fp8": torch.float8_e4m3fn},
    "gfx1102": {"fp8": torch.float8_e4m3fn},
    "gfx1150": {"fp8": torch.float8_e4m3fn},
    "gfx1151": {"fp8": torch.float8_e4m3fn},
    "gfx1170": {"fp8": torch.float8_e4m3fn},
    "gfx1171": {"fp8": torch.float8_e4m3fn},
    "gfx1200": {"fp8": torch.float8_e4m3fn},
    "gfx1201": {"fp8": torch.float8_e4m3fn},
    "gfx1250": {"fp8": torch.float8_e4m3fn},
    "gfx1250-strict": {"fp8": torch.float8_e4m3fn},
}

_8bit_fallback = torch.uint8


def get_dtype_fp8():
    # An AOT replay process hides the GPUs yet compiles for one arch, which
    # get_gfx_runtime() returns there.
    aot_replay = os.getenv("AITER_AOT_REPLAY") == "1"
    if not aot_replay and (torch.version.hip is None or not torch.cuda.is_available()):
        return _8bit_fallback
    from ..jit.utils.chip_info import get_gfx_runtime

    gfx = get_gfx_runtime()
    return defaultDtypes.get(gfx, {"fp8": _8bit_fallback})["fp8"]


# The two e4m3 encodings are mutually exclusive in hardware: gfx942 implements
# e4m3fnuz (max 240, exponent bias 8) and gfx950 implements OCP e4m3fn (max 448,
# bias 7). See defaultDtypes above.
_E4M3_FLAVORS = tuple(
    d
    for d in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e4m3fnuz", None),
    )
    if d is not None
)


def normalize_fp8_dtype(dtype):
    """Map either e4m3 encoding onto the one the running GPU implements.

    Which e4m3 flavor exists is a property of the chip, not of the model, so a
    tuning shape list naming the other flavor describes an unrunnable
    configuration rather than a distinct problem. Left alone it fails deep in
    ``_aiter_dtype_id`` as "Unsupported dtype: torch.float8_e4m3fn", because
    ``_torch_to_aiter_dtype`` is built from the arch-native ``fp8`` alias and so
    only ever contains one of the two.

    Non-fp8 dtypes and e5m2 are returned unchanged. If the arch is unknown,
    ``fp8`` falls back to uint8, in which case we also pass through rather than
    silently reinterpreting fp8 data as integers.
    """
    if dtype in _E4M3_FLAVORS and fp8 in _E4M3_FLAVORS and dtype is not fp8:
        return fp8
    return dtype


i4x2 = getattr(torch, "int4", _8bit_fallback)
fp4x2 = getattr(torch, "float4_e2m1fn_x2", _8bit_fallback)
fp8 = get_dtype_fp8()
fp8_e8m0 = getattr(torch, "float8_e8m0fnu", _8bit_fallback)
# torch has no MXFP6 (E2M3) dtype. This is a request token, not a tensor dtype:
# fused_moe(quant_dtype_a=dtypes.fp6) selects the W4A6 MoE kernels. uint16 is used
# by no other MoE activation or weight format, and, unlike a uint8 alias, it
# never equals the arch-less fp8 fallback.
fp6 = torch.uint16
fp16 = torch.float16
bf16 = torch.bfloat16
fp32 = torch.float32
u32 = torch.uint32
i32 = torch.int32
i16 = torch.int16
i8 = torch.int8
u8 = torch.uint8
i64 = torch.int64
u64 = torch.uint64

d_dtypes = {name: globals()[name] for name in aiter_dtypes}

globals().update({f"AITER_DTYPE_{name}": idx for name, idx in aiter_dtypes.items()})
_torch_to_aiter_dtype = {globals()[name]: idx for name, idx in aiter_dtypes.items()}


def _aiter_dtype_id(dtype) -> int:
    """torch dtype -> AiterDtype enum id, or raise with the same message the
    former `assert dtype in _torch_to_aiter_dtype` produced."""
    try:
        return _torch_to_aiter_dtype[dtype]
    except KeyError:
        raise AssertionError(f"Unsupported dtype: {dtype}") from None


# Resolved on first use rather than at import time: aiter.jit.core imports this
# module, so a top-level import would close the cycle.
_aiter_tensor_cls = None


def torch_to_aiter_pybind(tensor: torch.Tensor):
    """Convert torch.Tensor to pybind aiter_tensor_t for passing to C++ ops.

    Unlike torch_to_aiter() which returns a ctypes aiter_tensor_t struct,
    this function constructs a *pybind11* aiter_tensor_t via
    module_aiter_core.  The two types are not interchangeable.

    Called once per tensor argument of every ffi_type="pybind" op, so the class
    lookup is cached: resolving it per call cost a sys.modules round trip plus a
    get_module() dict lookup for work whose answer never changes.
    """
    global _aiter_tensor_cls
    if _aiter_tensor_cls is None:
        from ..jit.core import get_module

        _aiter_tensor_cls = get_module("module_aiter_core").aiter_tensor_t

    shape = tensor.shape
    ndim = len(shape)
    assert ndim <= 8, f"aiter_tensor_t supports at most 8 dims, got {ndim}"
    dtype_ = _aiter_dtype_id(tensor.dtype)

    return _aiter_tensor_cls(
        tensor.data_ptr(),
        tensor.numel(),
        ndim,
        list(shape),
        list(tensor.stride()),
        dtype_,
        # get_device() returns the ordinal directly, and already answers -1 for a
        # CPU tensor; `.device.index` materializes a torch.device to say the same
        # thing and then needs None folded to -1.
        tensor.get_device(),
    )


def torch_to_aiter(tensor: torch.Tensor) -> aiter_tensor_t:
    """This is for ctypes binding.
    torch.Tensor -> aiter_tensor_t, zero-copy, points to the same GPU memory.

    On the hot path of every ffi_type="ctypes" op, so each torch attribute is
    read exactly once and shape/strides go in as whole tuples: the per-tensor
    cost is O(1) in ndim rather than O(ndim). `tensor.stride()` (no arg) hands
    back the full tuple, and ctypes arrays accept slice assignment, so no
    per-dim Python loop is needed.
    """
    shape = tensor.shape
    strides = tensor.stride()
    ndim = len(shape)
    assert ndim <= 8, f"aiter_tensor_t supports at most 8 dims, got {ndim}"
    dtype_ = _aiter_dtype_id(tensor.dtype)
    # device.index is None for CPU tensors (and for an un-indexed device);
    # -1 is the C-side "not on a GPU" sentinel.
    index = tensor.device.index

    at = aiter_tensor_t()
    at.ptr = tensor.data_ptr()
    at.numel_ = tensor.numel()
    at.ndim = ndim
    at.shape[:ndim] = shape
    at.strides[:ndim] = strides
    at.dtype_ = dtype_
    at.device_id = -1 if index is None else index
    return at


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")


def str2tuple(v):
    """
    Convert string to int or tuple of ints.
    - "512" -> 512 (single value without comma returns int)
    - "512," -> (512,) (trailing comma returns tuple)
    - "512,1024" -> (512, 1024) (multiple values return tuple)
    """
    try:
        parts = [int(p.strip()) for p in v.strip("()").split(",") if p.strip()]
        # Return single value if only one element and no comma; otherwise return tuple
        if "," not in v and len(parts) == 1:
            return parts[0]
        return tuple(parts)
    except Exception as e:
        raise argparse.ArgumentTypeError(f"invalid format of input: {v}") from e


def str2Dtype(v):
    def _convert(s):
        if s.lower() == "none":
            return None
        elif s in d_dtypes:
            return d_dtypes[s]
        else:
            from ..ops.enum import QuantType

            # Case-insensitive lookup for QuantType
            s_lower = s.lower()
            for name in dir(QuantType):
                if not name.startswith("_") and name.lower() == s_lower:
                    return getattr(QuantType, name)
            raise ValueError(f"'{s}' not in d_dtypes or QuantType")

    try:
        parts = [p.strip() for p in v.strip("()").split(",") if p.strip()]
        # Return single value if only one element and no comma; otherwise return tuple
        if len(parts) == 1 and "," not in v:
            return _convert(parts[0])
        return tuple(_convert(p) for p in parts)
    except Exception as e:
        raise argparse.ArgumentTypeError(f"invalid format of type: {v}") from e


def str2ActivationType(s):
    from ..ops.enum import ActivationType

    s = str(s)
    members = getattr(ActivationType, "__members__", None)
    if members is not None:
        s_lower = s.lower()
        for name, member in members.items():
            if name.lower() == s_lower:
                return member
        raise argparse.ArgumentTypeError(f"invalid activation type: {s}")
    try:
        return getattr(ActivationType, s.capitalize())
    except AttributeError as e:
        raise argparse.ArgumentTypeError(f"invalid activation type: {s}") from e
