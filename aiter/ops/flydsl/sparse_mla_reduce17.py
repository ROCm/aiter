# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Raw17 host bridge for the complete native Sparse MLA split consumer."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from .kernels.sparse_mla_reduce17 import build_sparse_mla_reduce17
from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg


def _offset_range(axes, tail=0):
    """Exact extremal element offsets of an affine rectangular access."""
    low, high = 0, tail
    for count, stride in axes:
        distance = (count - 1) * stride
        low += min(0, distance)
        high += max(0, distance)
    return low, high


def _checked_access(name, tensor, offsets):
    """Check actual storage and native signed-i32 byte-address arithmetic."""
    low, high = offsets
    itemsize = tensor.element_size()
    if not -(1 << 31) <= low * itemsize or (high + 1) * itemsize > (1 << 31):
        raise ValueError(f"{name} access exceeds native signed-i32 byte offsets")
    storage = tensor.untyped_storage()
    base = storage.data_ptr()
    address = tensor.data_ptr()
    begin, end = address + low * itemsize, address + (high + 1) * itemsize
    if not 0 < address < (1 << 64) or not base <= begin <= end <= base + storage.nbytes():
        raise ValueError(f"{name} raw17 access is outside its actual storage")
    return begin, end


def _overlaps(left, right):
    return left[0] < right[1] and right[0] < left[1]


def _checked_pointer(name, tensor, dtype, device):
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype:
        raise TypeError(f"{name} must be a {dtype} tensor")
    if tensor.device != device or tensor.device.type != "cuda":
        raise ValueError(f"{name} must be on the output device {device}")
    if tensor.data_ptr() % tensor.element_size():
        raise ValueError(f"{name} pointer is not naturally aligned")
    return ptr_arg(tensor, fx.BFloat16 if dtype == torch.bfloat16 else fx.Int32 if dtype == torch.int32 else fx.Float32)


def sparse_mla_reduce17(
    output_ptr, exp_sums_ptr, max_logits_ptr, logits_ptr, sink_token_ptr,
    stride_output_bs, stride_output_len, stride_output_kv_head, stride_output_group_size,
    stride_exp_sums_seq, stride_exp_sums_head, stride_exp_sums_part,
    stride_logits_seq, stride_logits_head, stride_logits_part, stride_logits_group,
    query_start_loc_ptr, *, splits, batch_size, kv_heads, query_length=1,
    query_group_size=1, use_sinks=True, is_varlen=False, stream=None,
):
    """Write the given BF16 output, retaining all native raw17 positional args.

    The three FP32 buffers contain normalized per-partition output, natural
    maxima and local exp sums. Their addressing is entirely stride-driven.
    """
    if not isinstance(output_ptr, torch.Tensor):
        raise TypeError("output_ptr must be a tensor")
    if type(splits) is not int or not 1 <= splits <= 32:
        raise ValueError("gfx1250 raw17 requires 1 <= splits <= 32")
    if type(query_group_size) is not int or not 1 <= query_group_size < 2 ** 31:
        raise ValueError("query_group_size must be a positive signed i32")
    if any(type(value) is not bool for value in (use_sinks, is_varlen)):
        raise TypeError("use_sinks and is_varlen must be bool")
    strides = (stride_output_bs, stride_output_len, stride_output_kv_head, stride_output_group_size,
               stride_exp_sums_seq, stride_exp_sums_head, stride_exp_sums_part,
               stride_logits_seq, stride_logits_head, stride_logits_part, stride_logits_group)
    if any(type(value) is not int or not -(2 ** 31) <= value < 2 ** 31 for value in strides):
        raise ValueError("raw17 strides must be signed i32 element offsets")
    if any(type(value) is not int or not 0 <= value < 2 ** 31
           for value in (batch_size, kv_heads, query_length)):
        raise ValueError("launch dimensions must be nonnegative signed i32")
    if query_length * query_group_size >= 2 ** 31:
        raise ValueError("query_length * query_group_size exceeds signed i32")
    device = output_ptr.device
    pointers = [_checked_pointer(name, tensor, dtype, device) for name, tensor, dtype in (
        ("output_ptr", output_ptr, torch.bfloat16),
        ("exp_sums_ptr", exp_sums_ptr, torch.float32),
        ("max_logits_ptr", max_logits_ptr, torch.float32),
        ("logits_ptr", logits_ptr, torch.float32),
    )]
    if sink_token_ptr is None:
        pointers.append(flyc.from_c_void_p(fx.Float32, 0))
    else:
        pointers.append(_checked_pointer("sink_token_ptr", sink_token_ptr, torch.float32, device))
    if query_start_loc_ptr is None:
        if is_varlen:
            raise ValueError("is_varlen requires query_start_loc_ptr")
        query_pointer = flyc.from_c_void_p(fx.Int32, 0)
    else:
        query_pointer = _checked_pointer("query_start_loc_ptr", query_start_loc_ptr, torch.int32, device)
    if batch_size == 0 or kv_heads == 0 or query_length == 0:
        return output_ptr
    eqgs_count = query_length * query_group_size
    stats_offsets = _offset_range(((batch_size, stride_exp_sums_seq),
                                  (kv_heads, stride_exp_sums_head),
                                  (splits, stride_exp_sums_part), (eqgs_count, 1)))
    logits_offsets = _offset_range(((batch_size, stride_logits_seq),
                                   (kv_heads, stride_logits_head),
                                   (splits, stride_logits_part),
                                   (eqgs_count, stride_logits_group)), 511)
    if is_varlen:
        # As in native, query_start_loc values are the caller's packed-sequence
        # contract. No device read or synchronization is inserted here. The
        # actual output's row count bounds the valid packed output envelope.
        if output_ptr.ndim == 0 or output_ptr.shape[0] == 0:
            raise ValueError("varlen output must have a nonempty packed row dimension")
        output_axes = ((output_ptr.shape[0], stride_output_len),)
    else:
        output_axes = ((batch_size, stride_output_bs), (query_length, stride_output_len))
    output_offsets = _offset_range((*output_axes, (kv_heads, stride_output_kv_head),
                                   (query_group_size, stride_output_group_size)), 511)
    output_range = _checked_access("output_ptr", output_ptr, output_offsets)
    reads = [("exp_sums_ptr", _checked_access("exp_sums_ptr", exp_sums_ptr, stats_offsets)),
             ("max_logits_ptr", _checked_access("max_logits_ptr", max_logits_ptr, stats_offsets)),
             ("logits_ptr", _checked_access("logits_ptr", logits_ptr, logits_offsets))]
    if use_sinks and sink_token_ptr is not None:
        reads.append(("sink_token_ptr", _checked_access(
            "sink_token_ptr", sink_token_ptr, (0, kv_heads * query_group_size - 1))))
    if is_varlen:
        reads.append(("query_start_loc_ptr", _checked_access(
            "query_start_loc_ptr", query_start_loc_ptr, (0, batch_size))))
    for name, access in reads:
        if _overlaps(output_range, access):
            raise ValueError(f"output_ptr overlaps the native restrict read input {name}")
    launch = build_sparse_mla_reduce17(str(device), splits, query_group_size,
                                      use_sinks, sink_token_ptr is not None, is_varlen)
    _run_compiled(launch, *pointers, *strides, query_pointer,
                  batch_size, kv_heads, query_length,
                  current_stream_arg(device) if stream is None else stream)
    return output_ptr


def sparse_mla_reduce17_contiguous(partial_o, partial_max, partial_sum, output,
                                   sink=None, *, stream=None):
    """Adapter for the original Opus [N,S,H,512] producer protocol."""
    if partial_o.ndim != 4 or partial_o.shape[-1] != 512:
        raise ValueError("partial_o must have shape [N,S,H,512]")
    n, splits, heads, _ = partial_o.shape
    if tuple(partial_max.shape) != (n, splits, heads) or tuple(partial_sum.shape) != (n, splits, heads):
        raise ValueError("partial_max and partial_sum must have shape [N,S,H]")
    if any(not tensor.is_contiguous() for tensor in (partial_o, partial_max, partial_sum)):
        raise ValueError("the original Opus split buffers must be contiguous")
    if output.ndim != 3 or tuple(output.shape) != (n, heads, 512) or output.stride(-1) != 1:
        raise ValueError("output must have shape [N,H,512] and unit last stride")
    return sparse_mla_reduce17(
        output, partial_sum, partial_max, partial_o, sink,
        output.stride(0), 0, output.stride(1), 0,
        splits * heads, 1, heads, splits * heads * 512, 512, heads * 512, 0, None,
        splits=splits, batch_size=n, kv_heads=heads, stream=stream,
    )
