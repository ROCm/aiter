# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""FlyDSL sparse MLA (DeepSeek Sparse Attention) forward for gfx950, 32 heads x 512 latent dims.

Every query token attends to its own list of selected KV slots; all heads share
one latent row (MQA), which is both K and V. fp8 e4m3fn q / kv without scales,
up to 2304 indices per token, bf16 out. Public entry of
``kernels/sparse_mla_h32_fp8_gfx950.py``, which documents the numerics.
"""

import functools
import math

import flydsl.expr as fx
import torch

from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.utility.graph_alloc import capture_scoped_cache, persistent_alloc

from .aot_launch import aot_factory

# Defines no kernel on import: build() does, and runs only on a cache miss.
from .kernels import sparse_mla_h32_fp8_gfx950 as kernel
from .kernels.tensor_shim import _run_compiled, current_stream_arg, ptr_arg

__all__ = [
    "flydsl_sparse_mla_h32_available",
    "flydsl_sparse_mla_h32_fwd",
    "kernel_name",
]

HEADS, DIM, MAX_TOPK = kernel.HEADS, kernel.DIM, kernel.MAX_TOPK
# Index rows up to this length take the kernel's `short` variants.
SHORT_TOPK = 4 * kernel.THREADS
# The kernel's two int32 counters (queries claimed, workgroups finished) follow
# the zero row; the buffer is padded to a whole 64-byte line.
_COUNTER_BYTES = 64
_NAME = "flydsl_sparse_mla_h32_fwd"
_LOG2_E = math.log2(math.e)


def flydsl_sparse_mla_h32_available() -> bool:
    """Whether ``flydsl_sparse_mla_h32_fwd`` runs on the live GPU (gfx950 only)."""
    return get_gfx_runtime() == "gfx950"


def _row_bytes(kv: torch.Tensor) -> int:
    return kv.stride(0) * kv.element_size()


def _variant(kv: torch.Tensor, indices: torch.Tensor) -> tuple[bool, bool, bool]:
    """(wide, idx64, short): the kernel's compile-time variant for this pool and these indices."""
    # The buffer path addresses the pool with 32-bit offsets and needs the
    # masked row, -1, to wrap to an offset past the pool.
    wide = (kv.shape[0] + 1) * _row_bytes(kv) > 2**32
    return wide, indices.dtype == torch.int64, indices.shape[1] <= SHORT_TOPK


def kernel_name(kv: torch.Tensor, indices: torch.Tensor) -> str:
    """The name of the compiled kernel a call with this pool and these indices runs."""
    return kernel.variant_name(*_variant(kv, indices))


@aot_factory("sparse_mla_h32_fp8_gfx950")
@functools.cache
def _launcher(wide: bool, idx64: bool, short: bool, device: torch.device):
    # device only keys the launcher in memory: a JIT launcher's compiled handle
    # is bound to the device of its first launch.
    return kernel.build(wide, idx64, short)


@capture_scoped_cache
def _zero_row(device: torch.device, stream: torch.cuda.Stream) -> torch.Tensor:
    # What a pool on the kernel's 64-bit path needs beside it: DIM zero bytes,
    # the row a masked key loads, then the counters its workgroups claim queries
    # from, which a launch leaves at zero. One per (device, stream): launches on one
    # stream are ordered, and launches on two streams must not share counters.
    # Never evicted: a captured graph may point at it.
    with persistent_alloc(device):
        return torch.zeros(DIM + _COUNTER_BYTES, dtype=torch.uint8, device=device)


def flydsl_sparse_mla_h32_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sparse MLA forward: out[t, h] = softmax_k(q[t, h] . kv[idx[t, k]] * sm_scale) @ kv[idx[t, k]][:512].

    q [T, 32, 512] (cast to kv's fp8 dtype); kv [N, ..., >= 512] fp8 e4m3fn
    whose rows are addressed by kv.stride(0) (the first 512 entries are the
    latent; rows 16-byte aligned); indices [T, topk] int32 or int64 slots,
    1 <= topk <= 2304, an id outside [0, N) masked. Returns bf16 [T, 32, 512],
    written into ``out`` when given; a token with no valid id gives zeros.

    One workgroup per compute unit works through the queries, with no
    workspace: besides ``out`` (when not given), a call allocates only the
    copies it needs (q cast to fp8, contiguous and 16-byte aligned; indices
    contiguous) and, the first time a pool of the larger class is used on a
    (device, stream), the buffer below. The first call per pool-size class
    (``(N + 1) * row stride`` up to 2**32 bytes, or above), index dtype and
    top-k class (up to 2048, or above) loads or compiles its kernel: do that
    before graph capture.

    A pool of the larger class also uses a 576-byte buffer kept per (device,
    stream): a zero row and the counters its workgroups claim queries from.
    Launches that share it must not overlap, so run them on the stream they
    were issued or captured on. A launch leaves the counters at zero when it
    completes; after a launch the device aborted they are not.

    Graph capture: a call inside ``torch.cuda.graph`` records the kernel
    launch, the cast or copy of q or indices when the call needs one and, for
    a pool of the larger class captured with no earlier call on that stream,
    the creation of that buffer, which then belongs to the graph. That needs
    torch >= 2.10 (see ``aiter.utility.graph_alloc``); on an older torch, call
    once on the capture stream before capturing.
    """
    if not q.is_cuda:
        raise ValueError(f"{_NAME}: q must be on a HIP device")
    if not flydsl_sparse_mla_h32_available():
        raise RuntimeError(f"{_NAME} requires gfx950, running on {get_gfx_runtime()}")
    for name, tensor in (("kv", kv), ("indices", indices), ("out", out)):
        if tensor is not None and tensor.device != q.device:
            raise ValueError(f"{_NAME}: {name} must be on {q.device}")
    if (
        kv.dtype != torch.float8_e4m3fn
        or kv.dim() < 2
        or kv.shape[-1] < DIM
        or kv.stride(-1) != 1
        or math.prod(kv.shape[1:-1]) != 1
        or not 1 <= kv.shape[0] < 2**31
        or not DIM <= kv.stride(0) < 2**31
        or kv.stride(0) % 16
        or kv.data_ptr() % 16
    ):
        raise ValueError(
            f"{_NAME}: kv must be OCP fp8 e4m3 [N, ..., >= {DIM}] with singleton middle dimensions, "
            "1 <= N < 2^31, contiguous latent rows and a 16-byte-aligned base and row stride below 2^31"
        )
    if not math.isfinite(sm_scale) or sm_scale <= 0:
        raise ValueError(f"{_NAME}: sm_scale must be finite and positive")
    if not q.is_floating_point():
        raise ValueError(f"{_NAME}: q must have a floating-point dtype")
    if q.dim() != 3 or q.shape[1] != HEADS or q.shape[2] != DIM:
        raise ValueError(
            f"{_NAME}: q must be [T, {HEADS}, {DIM}], got {tuple(q.shape)}"
        )
    num_tokens = q.shape[0]
    if (
        indices.dim() != 2
        or indices.shape[0] != num_tokens
        or indices.dtype not in (torch.int32, torch.int64)
        or not 1 <= indices.shape[1] <= MAX_TOPK
    ):
        raise ValueError(
            f"{_NAME}: indices must be int32/int64 [T, topk], 1 <= topk <= {MAX_TOPK}, got {tuple(indices.shape)}"
        )
    q = q.to(kv.dtype).contiguous()
    if q.data_ptr() % 16:
        q = q.clone()
    if out is None:
        out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    elif (
        out.shape != q.shape
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
        or out.data_ptr() % 16
    ):
        raise ValueError(
            f"{_NAME}: out must be a contiguous bf16 [T, {HEADS}, {DIM}] tensor"
        )
    if out.numel() and any(
        torch._C._overlaps(out, tensor) for tensor in (q, kv, indices)
    ):
        raise ValueError(f"{_NAME}: out must not overlap any input storage")
    if num_tokens == 0:
        return out
    indices = indices.contiguous()
    wide, idx64, short = _variant(kv, indices)
    sc = min(max(float(sm_scale) * _LOG2_E, kernel.SC_RANGE[0]), kernel.SC_RANGE[1])
    with torch.cuda.device(q.device):
        zero_off = 0
        if wide:
            zero = _zero_row(q.device, torch.cuda.current_stream(q.device))
            zero_off = zero.data_ptr() - kv.data_ptr()
        _run_compiled(
            _launcher.lazy(wide, idx64, short, q.device),
            ptr_arg(q, kernel.F8),
            ptr_arg(kv, kernel.F8),
            ptr_arg(indices, fx.Int64 if idx64 else fx.Int32),
            ptr_arg(out, fx.BFloat16),
            num_tokens,
            min(num_tokens, get_cu_num()),
            indices.shape[1],
            _row_bytes(kv),
            kv.shape[0],
            sc,
            zero_off,
            current_stream_arg(q.device),
        )
    return out
