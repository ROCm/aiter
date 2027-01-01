# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Public-compiled main112/S1 dispatch with live arguments on every call.

The enclosing caller retains its gfx1250 gate and actual S1 split decision.
The two historical entry points share the complete FlyDSL API template.
"""

import functools
from numbers import Real

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.utils import env

from .kernels.sparse_mla_main112_s1_core import (
    build_sparse_mla_main112_s1 as _combined_builder,
)
from .kernels.sparse_mla_main112_s1_metadata import build_main112_metadata_extension
from .kernels.sparse_mla_main112_s1_pipeline_core import (
    build_sparse_mla_main112_s1 as _pipeline_builder,
)
from .kernels.sparse_mla_main112_s1_raw_core import (
    build_sparse_mla_main112_s1_raw as _raw_builder,
)
from .kernels.sparse_mla_main112_s1_small_core import (
    build_sparse_mla_main112_s1 as _small_builder,
)
from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg
from .sparse_mla_primary_dispatch import (
    main112_default_api_enabled,
    main112_small_default_api_enabled,
)

# Resolve the optional Torch API once; never cache a live stream handle.
_MAIN112_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_MAIN112_ADDRESS_END = 1 << 64
_MAIN112_METADATA_VALIDATE = None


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
        type(prefix_ptr) is not int
        or type(extend_ptr) is not int
        or type(output_ptr) is not int
        or type(tokens) is not int
        or not 1 <= tokens < (1 << 31)
    ):
        return False
    metadata_bytes = 4 * (tokens + 1)
    output_bytes = tokens * 65536
    metadata_limit = _MAIN112_ADDRESS_END - metadata_bytes
    output_limit = _MAIN112_ADDRESS_END - output_bytes
    if not (
        0 < prefix_ptr <= metadata_limit
        and 0 < extend_ptr <= metadata_limit
        and 0 < output_ptr <= output_limit
    ):
        return False
    output_end = output_ptr + output_bytes
    return (prefix_ptr + metadata_bytes <= output_ptr or output_end <= prefix_ptr) and (
        extend_ptr + metadata_bytes <= output_ptr or output_end <= extend_ptr
    )


_POINTER_TYPES = (
    fx.BFloat16,
    fx.BFloat16,
    fx.BFloat16,
    fx.Float32,
    fx.BFloat16,
    fx.Int32,
    fx.Int32,
    fx.Int32,
    fx.Int32,
)


def _main112_storage_contains(tensor):
    """Validate the metadata envelope without reading any device values."""
    if tensor.numel() == 0:
        return True
    if any(
        type(value) is not int or value < 0
        for value in (*tensor.shape, *tensor.stride())
    ):
        return False
    size = tensor.element_size()
    address = tensor.data_ptr()
    extent = 1 + sum(
        (dim - 1) * stride for dim, stride in zip(tensor.shape, tensor.stride())
    )
    storage = tensor.untyped_storage()
    base = storage.data_ptr()
    return (
        0 < address < _MAIN112_ADDRESS_END
        and address % size == 0
        and base <= address <= address + extent * size <= base + storage.nbytes()
        and address + extent * size <= _MAIN112_ADDRESS_END
    )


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
    return (
        0 < address < _MAIN112_ADDRESS_END
        and address % element_size == 0
        and base <= address <= end <= base + storage.nbytes()
        and end <= _MAIN112_ADDRESS_END
    )


def _validated_main112_s1_metadata(
    query,
    prefix,
    prefix_ids,
    prefix_ptr,
    extend,
    extend_ids,
    extend_ptr,
    sink,
    output,
    scale,
    num_splits=1,
    *,
    _query_metadata=None,
    _launch_addresses=None,
):
    """Validate this invocation's complete contract in one host-only call.

    The helper retains every dtype/rank/stride/device/storage-envelope check.
    Its content-keyed compiled handle holds no live arguments or GPU image.
    The existing combined/raw alias choice and current-stream launch are intact.
    """
    global _MAIN112_METADATA_VALIDATE
    if num_splits != 1 or not isinstance(scale, Real):
        return None
    try:
        scale_value = float(scale)
    except (OverflowError, TypeError, ValueError):
        return None
    if _query_metadata is None:
        if query.ndim != 3 or not query.is_cuda:
            return None
        query_device = query.device
    else:
        query_device = _query_metadata[1]
    if _MAIN112_METADATA_VALIDATE is None:
        _MAIN112_METADATA_VALIDATE = build_main112_metadata_extension().validate
    validated = _MAIN112_METADATA_VALIDATE(
        query,
        prefix,
        prefix_ids,
        prefix_ptr,
        extend,
        extend_ids,
        extend_ptr,
        sink,
        output,
        scale_value,
        query_device,
    )
    if validated is None:
        return None
    metadata, addresses = validated
    if _launch_addresses is not None:
        _launch_addresses.extend(addresses)
    return metadata


def can_use_sparse_mla_main112_s1(
    query,
    prefix,
    prefix_ids,
    prefix_ptr,
    extend,
    extend_ids,
    extend_ptr,
    sink,
    output,
    scale,
    num_splits=1,
):
    """Keep the public bool admission interface without launching a kernel."""
    return (
        _validated_main112_s1_metadata(
            query,
            prefix,
            prefix_ids,
            prefix_ptr,
            extend,
            extend_ids,
            extend_ptr,
            sink,
            output,
            scale,
            num_splits,
        )
        is not None
    )


@functools.lru_cache(maxsize=32)
def public_compiled_main112_s1(builder, device, width=512, heads=64, has_sink=True):
    """Cache only a builder/device/dimension type specialization.

    Typed null pointers and placeholder scalars are compilation inputs, not
    cached execution arguments. Public compile_only=True prohibits the initial
    kernel launch during compilation.
    """
    assert (width, heads) == (512, 64)
    launcher = builder(device, width, heads, has_sink)
    if getattr(launcher, "_aiter_aot", None):
        raise RuntimeError(
            "The main112/S1 public path requires an unbound JIT launcher"
        )
    pointers = tuple(
        flyc.from_c_void_p(dtype, None, assumed_align=2 if dtype == fx.BFloat16 else 4)
        for dtype in _POINTER_TYPES
    )
    scalars = (256, heads, width, 0, 0, 32768, 512, 512, 0.0)
    compiled = flyc.compile(
        launcher, *pointers, *scalars, fx.Stream(0), compile_only=True
    )
    if compiled is None:
        raise RuntimeError("Public compile_only=True did not return a CompiledFunction")
    return compiled


def clear_public_compiled_cache():
    """Invalidate after changing a factory's compile-time captures or options."""
    public_compiled_main112_s1.cache_clear()


def prewarm_sparse_mla_main112_s1(device):
    """Compile default/fallback specializations before capture or timing.

    This optional warmup is not a tuning switch. Normal eager execution also
    compiles the selected specialization on its first call.
    """
    global _MAIN112_METADATA_VALIDATE
    if _MAIN112_METADATA_VALIDATE is None:
        _MAIN112_METADATA_VALIDATE = build_main112_metadata_extension().validate
    with torch.cuda.device(device):
        index = torch.cuda.current_device()
        return (
            public_compiled_main112_s1(_combined_builder, index),
            public_compiled_main112_s1(_raw_builder, index),
            public_compiled_main112_s1(_pipeline_builder, index),
            public_compiled_main112_s1(_small_builder, index),
        )


def _launch_main112_s1_validated(
    query,
    prefix,
    prefix_ids,
    prefix_ptr,
    extend,
    extend_ids,
    extend_ptr,
    sink,
    output,
    scale,
    *,
    metadata,
    _launch_addresses=None,
):
    """Launch after one structural check and the caller's query-device guard.

    The normal route already holds that guard. This private entry repeats
    neither domain validation nor a current-device query on its fast path.
    """
    (
        query_shape,
        query_stride,
        prefix_shape,
        extend_shape,
        prefix_stride,
        query_device,
    ) = metadata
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
        (
            query_address,
            prefix_address,
            extend_address,
            sink_address,
            output_address,
            prefix_ptr_address,
            prefix_ids_address,
            extend_ptr_address,
            extend_ids_address,
        ) = _launch_addresses
    scale_value = float(scale)
    metadata_safe = _main112_metadata_disjoint(
        prefix_ptr_address,
        extend_ptr_address,
        output_address,
        tokens,
    )
    # N02 and N03 retain separate, content-keyed complete API factories.
    # The accepted N1 metadata alias has only one workgroup: all CSR
    # bounds are retained before its terminal output publication. Other
    # metadata/output overlaps keep the original raw factory.
    if main112_small_default_api_enabled(tokens, 1) and (metadata_safe or tokens == 1):
        builder = _small_builder
    elif metadata_safe and main112_default_api_enabled(tokens, 1):
        builder = _pipeline_builder
    else:
        builder = _combined_builder if metadata_safe else _raw_builder
    launcher = builder(query_device.index, width, heads, sink is not None)
    if env.compile.compile_only:
        # A cached callable must still honor a later compile-only phase.
        return None
    addresses = (
        query_address,
        prefix_address,
        extend_address,
        sink_address,
        output_address,
        prefix_ptr_address,
        prefix_ids_address,
        extend_ptr_address,
        extend_ids_address,
    )
    # tensor_shim owns compiled-handle caching and failed-compile cleanup.
    # Fixed pointer dtypes/ranks and unit-stride axes are proven by metadata;
    # the factory keys device, H/D and sink mode. Live strides remain scalars.
    if getattr(launcher, "_cf", None) is None:
        values = (
            query,
            prefix,
            extend,
            sink,
            output,
            prefix_ptr,
            prefix_ids,
            extend_ptr,
            extend_ids,
        )
        addresses = tuple(
            (
                ptr_arg(value, dtype)
                if value is not None
                else flyc.from_c_void_p(dtype, None)
            )
            for value, dtype in zip(values, _POINTER_TYPES)
        )
    return _run_compiled(
        launcher,
        *addresses,
        tokens,
        heads,
        width,
        prefix_shape[0],
        extend_shape[0],
        query_stride[0],
        query_stride[1],
        prefix_stride[0],
        scale_value,
        _main112_current_stream(query_device),
    )


def _run_main112_s1_validated(
    query,
    prefix,
    prefix_ids,
    prefix_ptr,
    extend,
    extend_ids,
    extend_ptr,
    sink,
    output,
    scale,
    *,
    metadata,
    _launch_addresses=None,
):
    """Guard direct public/Python14 calls after their single structural check."""
    query_device = metadata[-1]
    if torch.cuda.current_device() == query_device.index:
        return _launch_main112_s1_validated(
            query,
            prefix,
            prefix_ids,
            prefix_ptr,
            extend,
            extend_ids,
            extend_ptr,
            sink,
            output,
            scale,
            metadata=metadata,
            _launch_addresses=_launch_addresses,
        )
    with torch.cuda.device(query_device):
        return _launch_main112_s1_validated(
            query,
            prefix,
            prefix_ids,
            prefix_ptr,
            extend,
            extend_ids,
            extend_ptr,
            sink,
            output,
            scale,
            metadata=metadata,
            _launch_addresses=_launch_addresses,
        )


def sparse_mla_main112_s1_fwd(
    query,
    prefix,
    prefix_ids,
    prefix_ptr,
    extend,
    extend_ids,
    extend_ptr,
    sink,
    output,
    scale,
    *split_arguments,
):
    """The normal ten-argument public S1 fwd used by the package bridge."""
    assert (
        not split_arguments
    ), "This primary has no split inputs, partials or reduce kernel"
    assert output is not None
    addresses = []
    metadata = _validated_main112_s1_metadata(
        query,
        prefix,
        prefix_ids,
        prefix_ptr,
        extend,
        extend_ids,
        extend_ptr,
        sink,
        output,
        scale,
        _launch_addresses=addresses,
    )
    assert metadata is not None
    return _run_main112_s1_validated(
        query,
        prefix,
        prefix_ids,
        prefix_ptr,
        extend,
        extend_ids,
        extend_ptr,
        sink,
        output,
        scale,
        metadata=metadata,
        _launch_addresses=addresses,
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
            q,
            unified_kv,
            kv_indices_prefix,
            kv_indptr_prefix,
            kv,
            kv_indices_extend,
            kv_indptr_extend,
            attn_sink,
            out,
            softmax_scale,
            num_splits,
            _launch_addresses=addresses,
        )
    if metadata is None:
        from ..opus.mla import opus_mla_v4_prefill_a16w16_gfx1250_fwd

        return opus_mla_v4_prefill_a16w16_gfx1250_fwd(
            q,
            unified_kv,
            kv_indices_prefix,
            kv_indptr_prefix,
            kv,
            kv_indices_extend,
            kv_indptr_extend,
            attn_sink,
            out,
            softmax_scale,
            num_splits,
            partial_o,
            partial_max,
            partial_sum,
        )
    return _run_main112_s1_validated(
        q,
        unified_kv,
        kv_indices_prefix,
        kv_indptr_prefix,
        kv,
        kv_indices_extend,
        kv_indptr_extend,
        attn_sink,
        out,
        softmax_scale,
        metadata=metadata,
        _launch_addresses=addresses,
    )
