# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx950 FlyDSL per-token / per-channel GEMM with a row-major B (``gemm_a8w8``) for large M: 8-wave blocks that
stage A and B in LDS, FP8 or signed INT8 operands.

The kernel is ``kernels/gemm_a8w8_rowmajor_8wave.py``.
"""

from __future__ import annotations

import functools
import re

import torch
from torch import Tensor

from aiter.ops.flydsl.aot_launch import aot_factory
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, current_stream_arg

BLOCK_K = 128  # one v_mfma_f32_16x16x128_f8f6f4 step, or two v_mfma_i32_16x16x64_i8
NAME_PREFIX = "flydsl_a8w8_8w"
# (BLOCK_M, BLOCK_N) the tuner offers: LDS 256 * (BLOCK_M + BLOCK_N) bytes. The larger blocks are for grids of
# more workgroups than compute units; 128x128 fills the compute units of a smaller grid. The 192-row blocks sit
# between: two thirds of the workgroups of a 128-row block (one round where it needs two) at a step cost under
# the 256-row one's.
BLOCKS = ((256, 256), (192, 256), (192, 128), (128, 256), (128, 128))
_I32_MAX = 2**31
_FP8 = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)


def kernel_name(block_m: int, block_n: int, int8: bool) -> str:
    """kernelName of the ``block_m x block_n`` block."""
    q = "I8_I8" if int8 else "F8_F8"
    return f"{NAME_PREFIX}_{block_m}x{block_n}x{BLOCK_K}_{q}_B16"


# flydsl_a8w8_8w_{BM}x{BN}x{BK}_{QA}_{QW}_{OUT}
_KERNEL_NAME_RE = re.compile(
    rf"^{NAME_PREFIX}_(?P<block_m>\d+)x(?P<block_n>\d+)x(?P<block_k>\d+)_(?P<q>F8_F8|I8_I8)_B16$"
)


def parse_8wave_kernel_name(name: str) -> tuple[int, int, bool] | None:
    """(BLOCK_M, BLOCK_N, INT8 operands) of a ``flydsl_a8w8_8w_`` kernelName, or None."""
    m = _KERNEL_NAME_RE.fullmatch(name)
    if m is None or int(m["block_k"]) != BLOCK_K:
        return None
    block_m, block_n = int(m["block_m"]), int(m["block_n"])
    if (block_m, block_n) not in BLOCKS:
        return None
    return block_m, block_n, m["q"] == "I8_I8"


def _big_out(block_m: int, block_n: int, M: int, N: int) -> bool:
    """Whether C (rows and columns padded to the block) passes the 32-bit offsets of one buffer descriptor."""
    return (M + block_m) * (N + block_n) * 2 >= _I32_MAX


def fits_shape(block_m: int, block_n: int, M: int, N: int, K: int) -> bool:
    """Whether the ``block_m x block_n`` block can run this shape: whole 128-K steps, whole 4-column store groups,
    and the offsets of A, of B and of two m-blocks of C (rows and columns padded to the block) in 32 bits.
    """
    if M <= 0 or N <= 0 or K <= 0 or K % BLOCK_K or N % 4:
        return False
    padded_n = N + block_n
    return not (
        (M + block_m) * K >= _I32_MAX
        or padded_n * K >= _I32_MAX
        or 2 * block_m * padded_n * 2 >= _I32_MAX
    )


@aot_factory("gemm_a8w8_rowmajor_8wave")
@functools.lru_cache(maxsize=1024)
def compile_rowmajor_8wave_gemm(
    N: int,
    K: int,
    block_m: int,
    block_n: int,
    int8: bool,
    out_dtype: torch.dtype = torch.bfloat16,
    big_out: bool = False,
    s16: bool = False,
):
    """Compile (and memoize) a row-major-B 8-wave launcher for one (N, K)."""
    from .kernels.gemm_a8w8_rowmajor_8wave import compile_gemm_a8w8_rowmajor_8wave

    return compile_gemm_a8w8_rowmajor_8wave(
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        N=N,
        K=K,
        out_bf16=out_dtype == torch.bfloat16,
        int8=int8,
        big_out=big_out,
        s16=s16,
    )


def _as_1d(scale: Tensor, length: int, name: str, dtype: torch.dtype) -> Tensor:
    """A ``(L,)`` / ``(L, 1)`` / ``(1, L)`` scale as contiguous 1-D ``dtype`` (no copy when it already is)."""
    flat = scale.reshape(-1)
    if flat.numel() != length:
        raise ValueError(
            f"[FlyDSL a8w8 8wave] {name} must have {length} elements, got {tuple(scale.shape)}"
        )
    if flat.dtype != dtype:
        flat = flat.to(dtype)
    return flat.contiguous()


def flydsl_rowmajor_8wave_gemm_a8w8(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    block_m: int,
    block_n: int,
    int8: bool,
) -> Tensor:
    """Run the row-major-B 8-wave per-token GEMM; writes into ``Out`` and returns it.

    XQ: ``(M, K)``, WQ: ``(N, K)`` row-major, both fp8 e4m3 or both int8 (``int8``). x_scale: per-token,
    w_scale: per-channel; fp32, or both of Out's dtype (the kernel then reads them as they are). Out: ``(M, N)``
    bf16 or fp16. M and N need not be multiples of the block; N needs whole 4-column groups, K whole 128-K steps.
    """
    if XQ.dim() != 2 or WQ.dim() != 2:
        raise ValueError(
            f"[FlyDSL a8w8 8wave] A/B must be 2-D, got {tuple(XQ.shape)}, {tuple(WQ.shape)}"
        )
    if int8:
        if XQ.dtype != torch.int8 or WQ.dtype != torch.int8:
            raise ValueError("[FlyDSL a8w8 8wave] an I8_I8 kernel needs int8 A and B")
    elif XQ.dtype not in _FP8 or WQ.dtype not in _FP8:
        raise ValueError("[FlyDSL a8w8 8wave] an F8_F8 kernel needs fp8 A and B")
    if Out.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(
            f"[FlyDSL a8w8 8wave] only bf16 / fp16 output is supported, got {Out.dtype}"
        )
    M, K = XQ.shape
    N = WQ.shape[0]
    if K != WQ.shape[1]:
        raise ValueError(
            f"[FlyDSL a8w8 8wave] K mismatch: A.K={K} vs B.K={WQ.shape[1]}"
        )
    if tuple(Out.shape) != (M, N):
        raise ValueError(
            f"[FlyDSL a8w8 8wave] Out must be ({M}, {N}), got {tuple(Out.shape)}"
        )
    if M == 0 or N == 0:
        return Out
    block_m, block_n, int8 = int(block_m), int(block_n), bool(int8)
    if not fits_shape(block_m, block_n, M, N, K):
        raise ValueError(
            f"[FlyDSL a8w8 8wave] {block_m}x{block_n} cannot run M={M} N={N} K={K}"
        )
    # flat 1-byte views: their extent is the kernel's read bound
    xq = XQ.contiguous().view(torch.int8).view(-1)
    wq = WQ.contiguous().view(torch.int8).view(-1)
    # like CK: fp32 scales, or scales of the output's dtype
    s16 = x_scale.dtype == Out.dtype and w_scale.dtype == Out.dtype
    s_dtype = Out.dtype if s16 else torch.float32
    sa = _as_1d(x_scale, M, "x_scale", s_dtype)
    sb = _as_1d(w_scale, N, "w_scale", s_dtype)
    out_contig = Out.contiguous()
    launcher = compile_rowmajor_8wave_gemm.lazy(
        N, K, block_m, block_n, int8, Out.dtype, _big_out(block_m, block_n, M, N), s16
    )
    _run_compiled(
        launcher,
        xq,
        wq,
        sa.data_ptr(),
        sb.data_ptr(),
        out_contig.data_ptr(),
        M,
        current_stream_arg(XQ.device),
    )
    if out_contig is not Out:
        Out.copy_(out_contig)
    return Out
