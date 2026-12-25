# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Full main144 primary adapter, preserving live pointers, scalar and stream."""

import functools
import math
import os
import struct
from numbers import Real
import torch
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.utils import env
from .sparse_mla_main144_core import build_sparse_mla_main144
from .sparse_mla_main112_s1_fwd import _main112_storage_contains
from .tensor_shim import current_raw_stream

POINTER_TYPES = (
    fx.BFloat16, fx.BFloat16, fx.BFloat16, fx.Float32, fx.BFloat16,
    fx.Int32, fx.Int32, fx.Int32, fx.Int32,
)

def validated_metadata(q, prefix, prefix_ids, prefix_ptr, extend, extend_ids,
                       extend_ptr, sink, out, scale, num_splits,
                       partial_o, partial_max, partial_sum, *, query_metadata=None,
                       validate_partials=True):
    """A structural miss preserves the original native validation/fallback.

    The base record retains Q strides. The split producer does not write O;
    the separate native reduce addresses O using O's own outer strides.
    No address or result is cached, and the instruction schedule is retained.
    """
    if type(num_splits) is not int or not 2 <= num_splits <= 32:
        return None
    if query_metadata is None:
        if q.ndim != 3 or q.device.type != "cuda":
            return None
        shape, device, dtype = q.shape, q.device, q.dtype
    else:
        shape, device, dtype = query_metadata
    n, h, d = shape
    if not all(type(x) is int and 0 <= x < (1 << 31) for x in shape):
        return None
    if (h, d) != (64, 512) or dtype != torch.bfloat16:
        return None
    q_stride = q.stride()
    if q_stride[2] != 1:
        return None
    if prefix.ndim != 2 or extend.ndim != 2:
        return None
    if prefix.shape[1:] != (d,) or extend.shape[1:] != (d,):
        return None
    if prefix.dtype != dtype or extend.dtype != dtype:
        return None
    prefix_stride, extend_stride = prefix.stride(), extend.stride()
    if prefix_stride[1] != 1 or extend_stride[1] != 1 or prefix_stride[0] != extend_stride[0]:
        return None
    if out is not None and (out.shape != shape or out.dtype != dtype or out.stride()[2] != 1):
        return None
    if sink is not None and (sink.shape != (h,) or sink.dtype != torch.float32 or not sink.is_contiguous()):
        return None
    for value in (prefix_ids, prefix_ptr, extend_ids, extend_ptr):
        if value.ndim != 1 or value.dtype != torch.int32 or not value.is_contiguous():
            return None
    if prefix_ptr.shape != (n + 1,) or extend_ptr.shape != (n + 1,):
        return None
    rows = n * num_splits * h
    if rows * d * 4 > (1 << 31) - 1:
        return None
    if validate_partials:
        for value, elements in ((partial_o, rows * d), (partial_max, rows), (partial_sum, rows)):
            if value is None or value.dtype != torch.float32 or not value.is_contiguous() or value.numel() < elements:
                return None
    values = (prefix, prefix_ids, prefix_ptr, extend, extend_ids, extend_ptr)
    if validate_partials:
        values += (partial_o, partial_max, partial_sum)
    if any(value.device != device for value in values):
        return None
    if sink is not None and sink.device != device or out is not None and out.device != device:
        return None
    ints = (*q_stride[:2], prefix_stride[0], prefix.shape[0], extend.shape[0])
    if not all(type(x) is int and 0 <= x < (1 << 31) for x in ints):
        return None
    if not isinstance(scale, Real):
        return None
    try:
        if not math.isfinite(struct.unpack("<f", struct.pack("<f", scale))[0]):
            return None
    except (OverflowError, TypeError, ValueError, struct.error):
        return None
    storage_tensors = (q, prefix, prefix_ids, prefix_ptr, extend, extend_ids, extend_ptr)
    if sink is not None:
        storage_tensors += (sink,)
    if out is not None:
        storage_tensors += (out,)
    if validate_partials:
        storage_tensors += (partial_o, partial_max, partial_sum)
    if not all(_main112_storage_contains(value) for value in storage_tensors):
        return None
    return shape, q_stride, prefix.shape, extend.shape, prefix_stride, device

@functools.lru_cache(maxsize=64)
def public_compiled_main144(device, width=512, heads=64, tokens=1, num_splits=2,
                            qo_n=32768, qo_h=512, kv_stride=512):
    launcher = build_sparse_mla_main144(device, width, heads, tokens, num_splits,
                                        qo_n, qo_h, kv_stride)
    if getattr(launcher, "_aiter_aot", None):
        raise RuntimeError("main144 requires an unbound JIT launcher")
    pointers = tuple(flyc.from_c_void_p(dtype, None,
        assumed_align=2 if dtype == fx.BFloat16 else 4) for dtype in POINTER_TYPES)
    partials = tuple(flyc.from_c_void_p(fx.Float32, None, assumed_align=4) for _ in range(3))
    compiled = flyc.compile(launcher, *pointers, 1, 1, 1.0,
        *partials, fx.Stream(0), compile_only=True)
    if compiled is None:
        raise RuntimeError("main144 compile_only did not return a CompiledFunction")
    return compiled

def launch_validated(q, prefix, prefix_ids, prefix_ptr, extend, extend_ids, extend_ptr,
                     sink, out, scale, num_splits, partial_o, partial_max, partial_sum,
                     *, metadata):
    shape, q_stride, prefix_shape, extend_shape, prefix_stride, device = metadata
    n, h, d = shape
    if n == 0:
        return None
    compiled = public_compiled_main144(device.index, d, h, n, num_splits,
                                      q_stride[0], q_stride[1], prefix_stride[0])
    # POSIX byte/str environments stay synchronized; parse present values live.
    if (b"COMPILE_ONLY" in os.environb if os.supports_bytes_environ
            else "COMPILE_ONLY" in os.environ) and env.compile.compile_only:
        return None
    return compiled(q.data_ptr(), prefix.data_ptr(), extend.data_ptr(),
        0 if sink is None else sink.data_ptr(), out.data_ptr(),
        prefix_ptr.data_ptr(), prefix_ids.data_ptr(), extend_ptr.data_ptr(), extend_ids.data_ptr(),
        prefix_shape[0], extend_shape[0], float(scale), partial_o.data_ptr(),
        partial_max.data_ptr(), partial_sum.data_ptr(), current_raw_stream(device))

def sparse_mla_main144_fwd(q, prefix, prefix_ids, prefix_ptr, extend, extend_ids,
                         extend_ptr, sink, out, scale, num_splits,
                         partial_o, partial_max, partial_sum):
    """Original Python14 signature; launches only its main144 primary."""
    metadata = validated_metadata(q, prefix, prefix_ids, prefix_ptr, extend,
        extend_ids, extend_ptr, sink, out, scale, num_splits, partial_o, partial_max, partial_sum)
    if metadata is None:
        raise ValueError("Input outside the complete H64 main144 adapter domain")
    device = metadata[-1]
    if torch.cuda.current_device() == device.index:
        return launch_validated(q, prefix, prefix_ids, prefix_ptr, extend, extend_ids,
            extend_ptr, sink, out, scale, num_splits, partial_o, partial_max, partial_sum,
            metadata=metadata)
    with torch.cuda.device(device):
        return launch_validated(q, prefix, prefix_ids, prefix_ptr, extend, extend_ids,
            extend_ptr, sink, out, scale, num_splits, partial_o, partial_max, partial_sum,
            metadata=metadata)
