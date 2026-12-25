# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Torch launch wrapper for the gfx1250 BF16/FP16 TDM GEMM."""

import functools

import torch

from aiter.aot.flydsl.aot_launch import aot_factory


@aot_factory("gemm_a16w16_tdm_gfx1250")
@functools.lru_cache(maxsize=128)
def _tdm_launcher(device: torch.device, *config):
    """``build_gemm_gfx1250(*config)`` for ``device``. The device keeps one
    launcher per device on the JIT path; an AOT entry serves every device."""
    from .kernels.gemm_a16w16_tdm_gfx1250 import build_gemm_gfx1250

    return build_gemm_gfx1250(*config, device_id=device.index)


def gemm_a16w16_tdm(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    *,
    block_m: int = 256,
    block_n: int = 256,
    block_k: int = 128,
    stages: int = 2,
    m_waves: int = 4,
    n_waves: int = 4,
    group_m: int = 0,
    mma_m: int = 16,
    mma_n: int = 16,
    mma_k: int = 32,
    split_k: int = 1,
    stream: torch.cuda.Stream | None = None,
    layout: str = "nt",
    interleave: bool = False,
    swiglu_col: int | None = None,
    out2: torch.Tensor | None = None,
    activation: str | None = None,
) -> torch.Tensor:
    """C = A[M,K] @ B[K,N]; FP16/BF16 output, optional bias.

    ``layout`` is ``nt`` or ``nn``. N means that dimension is contiguous
    (stride 1); T means the other dimension is contiguous. The other stride
    is the leading stride and may be larger than the contiguous size, so
    padded rows are allowed. C is always row-major. M and N may end on a
    partial tile; K must contain at least ``stages - 1`` complete tiles.
    No split-K tail: K must be divisible by split_k * block_k. split_k is the
    cluster size along the K split and must be in 1..9.
    ``interleave=True`` uses four quadrant tiles per wave and opposite serpentine
    orders on even/odd waves. It requires NT B and sufficiently large even wave
    tiles; the default schedule and split-K reduction semantics are unchanged.

    All split-K calls use FP32 partial workspace, one cluster barrier,
    and a fixed-order rank0 reduction. Output is rounded before bias.
    There are no atomic-policy arguments or completion counters.

    ``swiglu_col`` fuses a SwiGLU epilogue: B's columns from ``swiglu_col`` on are
    interleaved (gate, up) pairs, and ``silu(gate) * up`` of the rounded products
    goes to ``out2`` [M, (N - swiglu_col) / 2]. ``out`` is then [M, swiglu_col],
    or None at ``swiglu_col == 0``, where every column is activated.
    It requires interleave, split_k == 1, no bias and whole N tiles.

    ``activation="gelu_tanh"`` applies the tanh-approximate GELU to every
    column of the rounded post-bias tile, matching an unfused
    ``gelu(gemm(a, b) + bias)`` on the same output dtype. It requires
    interleave and split_k == 1, and does not combine with ``swiglu_col``.
    """
    import flydsl.expr as fx

    from aiter.jit.utils.chip_info import get_gfx_runtime

    from .kernels.gemm_a16w16_tdm_gfx1250 import (
        GEMM_DTYPE_BF16,
        GEMM_DTYPE_FP16,
        validate_gemm_gfx1250_config,
    )
    from .kernels.tensor_shim import _run_compiled, ptr_arg

    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("expected A[M,K] and B[K,N]")
    if a.dtype not in (torch.float16, torch.bfloat16) or b.dtype != a.dtype:
        raise ValueError("A and B must have the same FP16 or BF16 dtype")
    dtype_id = GEMM_DTYPE_FP16 if a.dtype is torch.float16 else GEMM_DTYPE_BF16
    if a.device != b.device or a.device.type != "cuda":
        raise ValueError("A and B must be on the same ROCm device")
    layout = layout.lower()
    if layout not in ("nn", "nt"):
        raise ValueError("layout must be 'nn' or 'nt'")
    m, k = a.shape
    n = b.shape[1]
    validate_gemm_gfx1250_config(
        m,
        n,
        k,
        block_m,
        block_n,
        block_k,
        stages,
        m_waves,
        n_waves,
        group_m,
        dtype_id,
        mma_m,
        mma_n,
        mma_k,
        layout == "nt",
        split_k,
        interleave,
    )
    a_leading_stride = _leading_stride(
        a, 1, 0, k, f"A does not satisfy the {layout.upper()} layout"
    )
    if layout == "nt":
        b_leading_stride = _leading_stride(
            b, 0, 1, k, "B does not satisfy the NT layout"
        )
    else:
        b_leading_stride = _leading_stride(
            b, 1, 0, n, "B does not satisfy the NN layout"
        )
    swiglu = swiglu_col is not None
    all_activated = swiglu and swiglu_col == 0
    out_n = swiglu_col if swiglu else n
    if swiglu:
        if not interleave:
            raise ValueError("swiglu epilogue requires interleave=True")
        if split_k != 1:
            raise ValueError("swiglu epilogue requires split_k == 1")
        if bias is not None:
            raise ValueError("swiglu epilogue does not support bias")
        if n % block_n:
            raise ValueError("swiglu epilogue requires N to be a multiple of block_n")
        if not 0 <= swiglu_col < n:
            raise ValueError("swiglu_col out of range")
        if swiglu_col % block_n:
            raise ValueError("swiglu_col must be a multiple of block_n")
        if (out is None) != all_activated:
            raise ValueError(
                "out must be None at swiglu_col == 0 and required otherwise"
            )
        if out2 is None:
            raise ValueError("swiglu epilogue requires out2")
        if out2.shape != (m, (n - swiglu_col) // 2):
            raise ValueError("out2 must be [M, (N - swiglu_col) / 2]")
        if out2.dtype != a.dtype or out2.device != a.device:
            raise ValueError("out2 must match the input dtype and device")
    elif out2 is not None:
        raise ValueError("out2 requires swiglu_col")
    if all_activated:
        # No tile takes the plain path, so the kernel never writes through out.
        out = out2
        out_n = out2.shape[1]
    elif out is None:
        out = torch.empty((m, (n + 7) // 8 * 8), device=a.device, dtype=a.dtype)[:, :n]
    if out.shape != (m, out_n) or out.dtype != a.dtype or out.device != a.device:
        raise ValueError("out must be [M,N] with the input dtype and device")
    c_leading_stride = _leading_stride(out, 1, 0, out_n, "out must be row-major [M,N]")
    c2_leading_stride = (
        _leading_stride(out2, 1, 0, out2.shape[1], "out2 must be row-major")
        if swiglu
        else c_leading_stride
    )
    if bias is not None and (
        bias.shape != (n,)
        or bias.dtype != a.dtype
        or bias.device != a.device
        or not bias.is_contiguous()
    ):
        raise ValueError("bias must be contiguous [N] with the input dtype and device")
    tensors = [a, b, out] + ([] if bias is None else [bias])
    if swiglu and not all_activated:
        tensors.append(out2)
        if m * c2_leading_stride > (2**32 - 1) // 2:
            raise ValueError("tensor offsets exceed the supported 32-bit byte range")
        out2_lo, out2_hi = _storage_span(out2)
        if any(_overlaps(out2_lo, out2_hi, t) for t in (a, b, out)):
            raise ValueError("out2 must not overlap the inputs or out")
    if any(t.data_ptr() % 16 for t in tensors):
        raise ValueError("all pointers must be 16-byte aligned")
    b_rows = n if layout == "nt" else k
    if (
        max(m * a_leading_stride, b_rows * b_leading_stride, m * c_leading_stride)
        > (2**32 - 1) // 2
    ):
        raise ValueError("tensor offsets exceed the supported 32-bit byte range")
    out_lo, out_hi = _storage_span(out)
    if any(
        _overlaps(out_lo, out_hi, t) for t in [a, b] + ([] if bias is None else [bias])
    ):
        raise ValueError("out must not overlap the inputs")
    with torch.cuda.device(a.device):
        arch = get_gfx_runtime()
        if arch != "gfx1250":
            raise ValueError(f"TDM GEMM requires gfx1250, got {arch}")
        if stream is None:
            stream = torch.cuda.current_stream()
        if stream.device != a.device:
            raise ValueError("stream must belong to the input device")
        dtype = fx.Float16 if dtype_id == GEMM_DTYPE_FP16 else fx.BFloat16
        mn_tiles = ((m + block_m - 1) // block_m) * ((n + block_n - 1) // block_n)
        # Allocate on the selected launch stream (also during capture).
        # Each invocation/graph owns its FP32 partials; no cached counters.
        with torch.cuda.stream(stream):
            workspace = (
                out
                if split_k == 1
                else torch.empty(
                    mn_tiles * split_k * block_m * block_n,
                    device=a.device,
                    dtype=torch.float32,
                )
            )
        has_bias = bias is not None
        b_k_contiguous = layout == "nt"
        launch = _tdm_launcher.lazy(
            a.device,
            dtype_id,
            block_m,
            block_n,
            block_k,
            stages,
            m_waves,
            n_waves,
            group_m,
            has_bias,
            b_k_contiguous,
            mma_m,
            mma_n,
            mma_k,
            split_k,
            interleave,
            swiglu,
            activation,
        )
        _run_compiled(
            launch,
            ptr_arg(a, dtype),
            ptr_arg(b, dtype),
            ptr_arg(out, dtype),
            ptr_arg(out if bias is None else bias, dtype),
            ptr_arg(workspace, dtype if split_k == 1 else fx.Float32),
            m,
            n,
            k,
            a_leading_stride,
            b_leading_stride,
            c_leading_stride,
            ptr_arg(out2 if swiglu else out, dtype),
            c2_leading_stride,
            swiglu_col if swiglu else 0,
            fx.Stream(stream.cuda_stream),
        )
        for tensor in tensors + [workspace]:
            tensor.record_stream(stream)
    return out


def _leading_stride(tensor, unit_dim, leading_dim, min_leading, message):
    unit, leading = tensor.stride(unit_dim), tensor.stride(leading_dim)
    if unit != 1 or leading < min_leading or leading * tensor.element_size() % 16 != 0:
        raise ValueError(
            f"{message}: expected stride({unit_dim}) == 1 and a 16-byte-aligned "
            f"leading stride({leading_dim}) >= {min_leading}; got stride={tuple(tensor.stride())}"
        )
    return int(leading)


def _storage_span(tensor):
    last = (tensor.shape[0] - 1) * tensor.stride(0) + (
        tensor.shape[1] - 1
    ) * tensor.stride(1)
    start = tensor.data_ptr()
    return start, start + (last + 1) * tensor.element_size()


def _overlaps(out_lo, out_hi, tensor):
    lo, hi = (
        _storage_span(tensor)
        if tensor.ndim == 2
        else (
            tensor.data_ptr(),
            tensor.data_ptr() + tensor.numel() * tensor.element_size(),
        )
    )
    return out_lo < hi and lo < out_hi
