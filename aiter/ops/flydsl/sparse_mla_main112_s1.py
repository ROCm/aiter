# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The complete unsplit H64 OPUS primary implemented with FlyDSL."""
import ctypes
import torch
import flydsl.compiler as flyc
import flydsl.expr as fx
from .kernels.tensor_shim import _run_compiled, current_stream_arg
from .kernels.main112_s1_core import build_native_h64_main_s1

def native_h64_main112_s1_fwd(query, prefix, prefix_ids, prefix_ptr, extend, extend_ids,
                             extend_ptr, sink, output, scale, *split_arguments):
    """Same ten main fwd inputs; only the actual S1 domain is accepted here."""
    tokens, heads, width = query.shape
    assert not split_arguments, "This primary has no split inputs, partials or reduce kernel"
    assert tokens >= 256 and (heads, width) == (64, 512)
    assert query.dtype == output.dtype == prefix.dtype == extend.dtype == torch.bfloat16
    assert query.shape == output.shape
    assert query.stride() == output.stride() == (32768, 512, 1)
    assert prefix.stride() == extend.stride() == (512, 1)
    assert sink is not None and sink.shape == (64,) and sink.dtype == torch.float32
    assert prefix_ptr.numel() >= tokens + 1 and extend_ptr.numel() >= tokens + 1
    for value in (prefix_ids, prefix_ptr, extend_ids, extend_ptr):
        assert value.dtype == torch.int32 and value.ndim == 1 and value.stride() == (1,)
    tensors = (query, prefix, extend, sink, output, prefix_ptr, prefix_ids, extend_ptr, extend_ids)
    assert all(value.device == query.device and value.is_contiguous() for value in tensors)
    types = (fx.BFloat16, fx.BFloat16, fx.BFloat16, fx.Float32, fx.BFloat16,
             fx.Int32, fx.Int32, fx.Int32, fx.Int32)
    pointers = [flyc.from_c_void_p(dtype, ctypes.c_void_p(value.data_ptr()),
                                 assumed_align=2 if dtype == fx.BFloat16 else 4)
                for value, dtype in zip(tensors, types)]
    scalars = (tokens, heads, width, prefix.shape[0], extend.shape[0], query.stride(0),
               query.stride(1), prefix.stride(0), float(scale))
    return _run_compiled(build_native_h64_main_s1(query.device.index, width, heads),
                         *pointers, *scalars, current_stream_arg(query.device))

def try_prefill(query, prefix, prefix_ids, prefix_ptr, extend, extend_ids,
                extend_ptr, sink, output, scale):
    tokens = query.shape[0]
    if query.shape[1:] != (64, 512) or tokens < 256 or query.dtype != torch.bfloat16:
        return None
    if prefix.ndim != 2 or extend.ndim != 2 or prefix.shape[1:] != (512,) or extend.shape[1:] != (512,):
        return None
    if sink is None or sink.shape != (64,) or sink.dtype != torch.float32:
        return None
    if output is not None and (output.shape != query.shape or output.dtype != query.dtype):
        return None
    if query.stride() != (32768, 512, 1) or (output is not None and output.stride() != query.stride()):
        return None
    if prefix.stride() != (512, 1) or extend.stride() != (512, 1):
        return None
    if prefix.dtype != query.dtype or extend.dtype != query.dtype:
        return None
    if any(t.ndim != 1 or t.dtype != torch.int32 or t.stride() != (1,) for t in (prefix_ids, prefix_ptr, extend_ids, extend_ptr)):
        return None
    if min(prefix_ptr.numel(), extend_ptr.numel()) < tokens + 1:
        return None
    tensors = (query, prefix, prefix_ids, prefix_ptr, extend, extend_ids, extend_ptr, sink)
    if output is not None:
        tensors += (output,)
    if not all(t.device == query.device and t.is_contiguous() for t in tensors):
        return None
    if output is None:
        output = torch.empty_like(query)
    native_h64_main112_s1_fwd(query, prefix, prefix_ids, prefix_ptr, extend,
                             extend_ids, extend_ptr, sink, output, scale)
    return output
