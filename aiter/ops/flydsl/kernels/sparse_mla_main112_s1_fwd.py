# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Public-compiled main112/S1 dispatch with live arguments on every call.

The enclosing caller retains its gfx1250 gate and actual S1 split decision.
Combined and complete raw factories are ordinary modules in this package.
"""

import functools
import math
import struct
from numbers import Real

import torch
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.utils import env

from .sparse_mla_main112_s1_alias import metadata_reads_disjoint_from_output
from .sparse_mla_main112_s1_core import (
    build_native_h64_main_s1 as _combined_builder,
)
from .sparse_mla_main112_s1_raw_core import (
    build_native_h64_main_s1 as _raw_builder,
)
from .tensor_shim import current_stream_arg


# Resolve the optional Torch API once; never cache a live stream handle.
_MAIN112_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_MAIN112_ADDRESS_END = 1 << 64


def _main112_current_stream(query_device):
    """The validated device is explicit, avoiding another torch.device wrapper."""
    if _MAIN112_RAW_STREAM is None:
        return current_stream_arg(query_device)
    return fx.Stream(_MAIN112_RAW_STREAM(query_device.index))


def _main112_metadata_disjoint(prefix_ptr, extend_ptr, output_ptr, tokens):
    """Exact range policy specialized for already-validated canonical H64/D512.

    Canonical Q/O stride (32768, 512, 1) makes its byte envelope N * 65536.
    Bounds include null and uint64 wrap protection. Overlap selects the complete
    raw factory, preserving the original order without rejecting the input.
    """
    if (
        type(prefix_ptr) is not int or type(extend_ptr) is not int
        or type(output_ptr) is not int or type(tokens) is not int
        or not 1 <= tokens < (1 << 31)
    ):
        return False
    metadata_bytes = 4 * (tokens + 1)
    output_bytes = tokens * 65536
    metadata_limit = _MAIN112_ADDRESS_END - metadata_bytes
    output_limit = _MAIN112_ADDRESS_END - output_bytes
    if not (
        0 < prefix_ptr <= metadata_limit and 0 < extend_ptr <= metadata_limit
        and 0 < output_ptr <= output_limit
    ):
        return False
    output_end = output_ptr + output_bytes
    return (
        (prefix_ptr + metadata_bytes <= output_ptr or output_end <= prefix_ptr)
        and (extend_ptr + metadata_bytes <= output_ptr or output_end <= extend_ptr)
    )


_POINTER_TYPES = (
    fx.BFloat16, fx.BFloat16, fx.BFloat16, fx.Float32, fx.BFloat16,
    fx.Int32, fx.Int32, fx.Int32, fx.Int32,
)


def _main112_storage_contains(tensor):
    """Validate the metadata envelope without reading any device values."""
    if tensor.numel() == 0:
        return True
    if any(type(value) is not int or value < 0 for value in (*tensor.shape, *tensor.stride())):
        return False
    size = tensor.element_size()
    address = tensor.data_ptr()
    extent = 1 + sum((dim - 1) * stride for dim, stride in zip(tensor.shape, tensor.stride()))
    storage = tensor.untyped_storage()
    base = storage.data_ptr()
    return (0 < address < _MAIN112_ADDRESS_END and address % size == 0
            and base <= address <= address + extent * size <= base + storage.nbytes()
            and address + extent * size <= _MAIN112_ADDRESS_END)


def _main112_dense_storage_contains(tensor, address, elements, element_size):
    """Keep the same storage envelope check after canonical strides are proven.

    Rank/stride/dtype validation has already established a dense element range.
    Reuse its size and this invocation's live address instead of reading the
    tensor's shape, strides, element size and address again for every operand.
    Empty operands retain the generic check's unconditional success.
    """
    if elements == 0:
        return True
    storage = tensor.untyped_storage()
    base = storage.data_ptr()
    end = address + elements * element_size
    return (0 < address < _MAIN112_ADDRESS_END and address % element_size == 0
            and base <= address <= end <= base + storage.nbytes()
            and end <= _MAIN112_ADDRESS_END)


def _validated_main112_s1_metadata(
    query, prefix, prefix_ids, prefix_ptr, extend, extend_ids, extend_ptr,
    sink, output, scale, num_splits=1, *, _query_metadata=None, _launch_addresses=None,
):
    """Validate once and return metadata only for this invocation.

    A None result leaves the existing native dispatch and errors intact.
    Aliasing is a builder choice within this domain, not an admission filter.
    The tuple holds shapes, strides and a device, never a tensor owner, runtime
    pointer, scale, stream or result. No invocation tuple is cached.
    """
    if num_splits != 1:
        return None
    if _query_metadata is None:
        if query.ndim != 3:
            return None
        query_device = query.device
        if query_device.type != "cuda":
            return None
        query_shape = query.shape
        query_dtype = query.dtype
    else:
        # Only the private normal-route bridge supplies this invocation tuple.
        # Its CUDA/rank3/H64/D512/bf16 query gate has already run.
        query_shape, query_device, query_dtype = _query_metadata
    tokens, heads, width = query_shape
    if type(tokens) is not int or type(heads) is not int or type(width) is not int:
        return None
    if tokens < 1 or (heads, width) != (64, 512):
        return None
    query_stride = query.stride()
    if query_dtype != torch.bfloat16 or query_stride != (32768, 512, 1):
        return None
    if prefix.ndim != 2 or extend.ndim != 2:
        return None
    prefix_shape = prefix.shape
    if prefix_shape[1:] != (512,):
        return None
    extend_shape = extend.shape
    if extend_shape[1:] != (512,):
        return None
    if prefix.dtype != query_dtype or extend.dtype != query_dtype:
        return None
    prefix_stride, extend_stride = prefix.stride(), extend.stride()
    if prefix_stride != (512, 1) or extend_stride != (512, 1):
        return None
    if sink is not None and (sink.shape != (64,) or sink.dtype != torch.float32):
        return None
    if output is not None and (
        output.shape != query_shape or output.dtype != query_dtype
        or output.stride() != query_stride
    ):
        return None
    if prefix_ptr.shape != (tokens + 1,) or extend_ptr.shape != (tokens + 1,):
        return None
    for value in (prefix_ids, prefix_ptr, extend_ids, extend_ptr):
        if value.ndim != 1 or value.dtype != torch.int32 or value.stride() != (1,):
            return None
    # Canonical Q/O and rank1/stride1 CSR checks already imply contiguous.
    # The exact rank2 (512, 1) KV strides imply contiguous storage too.
    # Keep all device predicates and the sink's remaining layout check.
    if not (
        prefix.device == query_device
        and prefix_ids.device == query_device
        and prefix_ptr.device == query_device
        and extend.device == query_device
        and extend_ids.device == query_device
        and extend_ptr.device == query_device
        and (sink is None or (sink.device == query_device and sink.is_contiguous()))
        and (output is None or output.device == query_device)
    ):
        return None
    if not (
        type(tokens) is int and 0 <= tokens < (1 << 31)
        and type(heads) is int and 0 <= heads < (1 << 31)
        and type(width) is int and 0 <= width < (1 << 31)
        and type(prefix_shape[0]) is int and 0 <= prefix_shape[0] < (1 << 31)
        and type(extend_shape[0]) is int and 0 <= extend_shape[0] < (1 << 31)
        and type(query_stride[0]) is int and 0 <= query_stride[0] < (1 << 31)
        and type(query_stride[1]) is int and 0 <= query_stride[1] < (1 << 31)
        and type(prefix_stride[0]) is int and 0 <= prefix_stride[0] < (1 << 31)
    ):
        return None
    if not isinstance(scale, Real):
        return None
    try:
        if not math.isfinite(struct.unpack("<f", struct.pack("<f", scale))[0]):
            return None
    except (OverflowError, TypeError, ValueError, struct.error):
        return None
    # No invocation addresses are cached: this list belongs only to this call.
    # Use the physical GPU argument order so the subsequent launch can reuse it.
    tensors = (query, prefix, extend, sink, output,
               prefix_ptr, prefix_ids, extend_ptr, extend_ids)
    addresses = [0 if tensor is None else tensor.data_ptr() for tensor in tensors]
    elements = (tokens * 32768, prefix_shape[0] * 512, extend_shape[0] * 512,
                64, tokens * 32768, tokens + 1, prefix_ids.shape[0],
                tokens + 1, extend_ids.shape[0])
    sizes = (2, 2, 2, 4, 2, 4, 4, 4, 4)
    for tensor, address, count, size in zip(tensors, addresses, elements, sizes):
        if tensor is not None and not _main112_dense_storage_contains(tensor, address, count, size):
            return None
    if _launch_addresses is not None:
        _launch_addresses.extend(addresses)
    return (query_shape, query_stride, prefix_shape, extend_shape,
            prefix_stride, query_device)


def can_use_sparse_mla_main112_s1(
    query, prefix, prefix_ids, prefix_ptr, extend, extend_ids, extend_ptr,
    sink, output, scale, num_splits=1,
):
    """Keep the public bool admission interface without launching a kernel."""
    return _validated_main112_s1_metadata(
        query, prefix, prefix_ids, prefix_ptr, extend, extend_ids, extend_ptr,
        sink, output, scale, num_splits,
    ) is not None


@functools.lru_cache(maxsize=32)
def public_compiled_main112_s1(builder, device, width=512, heads=64):
    """Cache only a builder/device/dimension type specialization.

    Typed null pointers and placeholder scalars are compilation inputs, not
    cached execution arguments. Public compile_only=True prohibits the initial
    kernel launch during compilation.
    """
    assert (width, heads) == (512, 64)
    launcher = builder(device, width, heads)
    if getattr(launcher, "_aiter_aot", None):
        raise RuntimeError("The main112/S1 public path requires an unbound JIT launcher")
    pointers = tuple(
        flyc.from_c_void_p(dtype, None, assumed_align=2 if dtype == fx.BFloat16 else 4)
        for dtype in _POINTER_TYPES
    )
    scalars = (256, heads, width, 0, 0, 32768, 512, 512, 0.0)
    compiled = flyc.compile(launcher, *pointers, *scalars, fx.Stream(0), compile_only=True)
    if compiled is None:
        raise RuntimeError("Public compile_only=True did not return a CompiledFunction")
    return compiled


def clear_public_compiled_cache():
    """Invalidate after changing a factory's compile-time captures or options."""
    public_compiled_main112_s1.cache_clear()


def prewarm_sparse_mla_main112_s1(device):
    """Compile both default/fallback specializations before capture or timing.

    This optional warmup is not a tuning switch. Normal eager execution also
    compiles the selected specialization on its first call.
    """
    with torch.cuda.device(device):
        index = torch.cuda.current_device()
        return (
            public_compiled_main112_s1(_combined_builder, index),
            public_compiled_main112_s1(_raw_builder, index),
        )


def _launch_main112_s1_validated(
    query, prefix, prefix_ids, prefix_ptr, extend, extend_ids, extend_ptr,
    sink, output, scale, *, metadata, _launch_addresses=None,
):
    """Launch after one structural check and the caller's query-device guard.

    The normal route already holds that guard. This private entry repeats
    neither domain validation nor a current-device query on its fast path.
    """
    query_shape, query_stride, prefix_shape, extend_shape, prefix_stride, query_device = metadata
    tokens, heads, width = query_shape
    # Addresses were read from this invocation during its envelope validation.
    # Direct private callers that do not provide them retain live pointer reads.
    if _launch_addresses is None:
        query_address = query.data_ptr()
        prefix_address = prefix.data_ptr()
        extend_address = extend.data_ptr()
        sink_address = 0 if sink is None else sink.data_ptr()
        output_address = output.data_ptr()
        prefix_ptr_address = prefix_ptr.data_ptr()
        prefix_ids_address = prefix_ids.data_ptr()
        extend_ptr_address = extend_ptr.data_ptr()
        extend_ids_address = extend_ids.data_ptr()
    else:
        (query_address, prefix_address, extend_address, sink_address, output_address,
         prefix_ptr_address, prefix_ids_address, extend_ptr_address,
         extend_ids_address) = _launch_addresses
    scale_value = float(scale)
    metadata_safe = _main112_metadata_disjoint(
        prefix_ptr_address, extend_ptr_address, output_address, tokens,
    )
    # The complete raw121be factory preserves the original ordering on fallback.
    builder = _combined_builder if metadata_safe else _raw_builder
    compiled = public_compiled_main112_s1(builder, query_device.index, width, heads)
    if env.compile.compile_only:
        # A cached callable must still honor a later compile-only phase.
        return None
    return compiled(
        query_address, prefix_address, extend_address, sink_address, output_address,
        prefix_ptr_address, prefix_ids_address, extend_ptr_address, extend_ids_address,
        tokens, heads, width, prefix_shape[0], extend_shape[0], query_stride[0],
        query_stride[1], prefix_stride[0], scale_value, _main112_current_stream(query_device),
    )


def _run_main112_s1_validated(
    query, prefix, prefix_ids, prefix_ptr, extend, extend_ids, extend_ptr,
    sink, output, scale, *, metadata, _launch_addresses=None,
):
    """Guard direct public/Python14 calls after their single structural check."""
    query_device = metadata[-1]
    if torch.cuda.current_device() == query_device.index:
        return _launch_main112_s1_validated(
            query, prefix, prefix_ids, prefix_ptr, extend, extend_ids, extend_ptr,
            sink, output, scale, metadata=metadata, _launch_addresses=_launch_addresses,
        )
    with torch.cuda.device(query_device):
        return _launch_main112_s1_validated(
            query, prefix, prefix_ids, prefix_ptr, extend, extend_ids, extend_ptr,
            sink, output, scale, metadata=metadata, _launch_addresses=_launch_addresses,
        )


def sparse_mla_main112_s1_fwd(
    query, prefix, prefix_ids, prefix_ptr, extend, extend_ids, extend_ptr,
    sink, output, scale, *split_arguments,
):
    """The normal ten-argument public S1 fwd used by the package bridge."""
    assert not split_arguments, "This primary has no split inputs, partials or reduce kernel"
    assert output is not None
    addresses = []
    metadata = _validated_main112_s1_metadata(
        query, prefix, prefix_ids, prefix_ptr, extend, extend_ids, extend_ptr,
        sink, output, scale, _launch_addresses=addresses,
    )
    assert metadata is not None
    return _run_main112_s1_validated(
        query, prefix, prefix_ids, prefix_ptr, extend, extend_ids, extend_ptr,
        sink, output, scale, metadata=metadata, _launch_addresses=addresses,
    )


def sparse_mla_main112_s1_native_fwd(
    q: torch.Tensor,
    unified_kv: torch.Tensor,
    kv_indices_prefix: torch.Tensor,
    kv_indptr_prefix: torch.Tensor,
    kv: torch.Tensor,
    kv_indices_extend: torch.Tensor,
    kv_indptr_extend: torch.Tensor,
    attn_sink: torch.Tensor | None,
    out: torch.Tensor,
    softmax_scale: float,
    num_splits: int = 1,
    partial_o: torch.Tensor | None = None,
    partial_max: torch.Tensor | None = None,
    partial_sum: torch.Tensor | None = None,
) -> None:
    """Python14 signature-compatible adapter for the original gfx1250 entry.

    In S1 the ignored partial objects are neither inspected nor forwarded to
    main112. Other calls keep the original native Python14 path and validation.
    The existing C15 entry retains responsibility for its native stream argument.
    """
    metadata = None
    addresses = []
    if out is not None:
        metadata = _validated_main112_s1_metadata(
            q, unified_kv, kv_indices_prefix, kv_indptr_prefix, kv,
            kv_indices_extend, kv_indptr_extend, attn_sink, out, softmax_scale,
            num_splits, _launch_addresses=addresses,
        )
    if metadata is None:
        from ...opus.mla import opus_mla_v4_prefill_a16w16_gfx1250_fwd

        return opus_mla_v4_prefill_a16w16_gfx1250_fwd(
            q, unified_kv, kv_indices_prefix, kv_indptr_prefix, kv,
            kv_indices_extend, kv_indptr_extend, attn_sink, out, softmax_scale,
            num_splits, partial_o, partial_max, partial_sum,
        )
    return _run_main112_s1_validated(
        q, unified_kv, kv_indices_prefix, kv_indptr_prefix, kv,
        kv_indices_extend, kv_indptr_extend, attn_sink, out, softmax_scale,
        metadata=metadata, _launch_addresses=addresses,
    )
