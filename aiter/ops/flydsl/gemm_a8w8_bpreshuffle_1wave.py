# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""1-wave, LDS-free CDNA4 (gfx950) backend for the FlyDSL a8w8 ptpc bpreshuffle GEMM (small and medium M)."""

from __future__ import annotations

import functools
import os
import re

import torch
from torch import Tensor

from aiter.ops.flydsl.aot_launch import aot_factory
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, current_stream_arg

BLOCK_K = 128  # one v_mfma_f32_16x16x128_f8f6f4 step
NAME_PREFIX = "flydsl_bpreshuffle_1w"
_I32_MAX = 2**31
_FP8 = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
# kernel name -> rows of an m-block, and (kernel name, N, K, output dtype,
# device, single m-block) -> (launcher, largest M the tile takes), of the
# launches this process has validated. launch_1wave serves them.
_BLOCK_ROWS: dict = {}
_LAUNCHES: dict = {}


def kernel_name(rt: int, ni: int) -> str:
    """kernelName of the ``16 rt x 16 ni`` tile."""
    return f"{NAME_PREFIX}_{16 * rt}x{16 * ni}x{BLOCK_K}_F8_F8_B16"


# flydsl_bpreshuffle_1w_{BM}x{BN}x{BK}_{QA}_{QW}_{OUT}
_KERNEL_NAME_RE = re.compile(
    rf"^{NAME_PREFIX}_(?P<block_m>\d+)x(?P<block_n>\d+)x(?P<block_k>\d+)_F8_F8_B16$"
)


def parse_1wave_kernel_name(name: str) -> tuple[int, int] | None:
    """(row tiles, column tiles) of a ``flydsl_bpreshuffle_1w_`` kernelName, or None."""
    m = _KERNEL_NAME_RE.fullmatch(name)
    if m is None or int(m["block_k"]) != BLOCK_K:
        return None
    block_m, block_n = int(m["block_m"]), int(m["block_n"])
    if block_m % 16 or block_n % 16 or not block_m or not block_n:
        return None
    return block_m // 16, block_n // 16


def fits_shape(rt: int, ni: int, M: int, N: int, K: int) -> bool:
    """Whether the ``16 rt x 16 ni`` tile can run this shape: whole 128-K steps, B in ``shuffle_weight`` 16-row
    groups, and every buffer offset (rows and columns padded to the tile) in 32 bits."""
    if M <= 0 or N <= 0 or K <= 0 or K % BLOCK_K or N % 16:
        return False
    padded_m = M + 16 * rt
    padded_n = N + 16 * ni
    return not (
        padded_m * K >= _I32_MAX
        or padded_n * K >= _I32_MAX
        or padded_m * padded_n * 2 >= _I32_MAX
    )


@aot_factory("gemm_a8w8_fp8_1wave")
@functools.lru_cache(maxsize=1024)
def compile_1wave_gemm(
    N: int,
    K: int,
    rt: int,
    ni: int,
    out_dtype: torch.dtype = torch.bfloat16,
    w_nt: bool = False,
    a_nt: bool = False,
):
    """Compile (and memoize) a 1-wave launcher for one (N, K)."""
    from .kernels.gemm_a8w8_bpreshuffle_1wave import compile_gemm_fp8_ptpc_1wave

    return compile_gemm_fp8_ptpc_1wave(
        RT=rt,
        NI=ni,
        N=N,
        K=K,
        out_bf16=out_dtype == torch.bfloat16,
        w_nt=w_nt,
        a_nt=a_nt,
    )


def _as_1d_fp32(scale: Tensor, length: int, name: str) -> Tensor:
    """A ``(L,)`` / ``(L, 1)`` / ``(1, L)`` scale as contiguous 1-D fp32 (no copy when it already is)."""
    flat = scale.reshape(-1)
    if flat.numel() != length:
        raise ValueError(
            f"[FlyDSL 1wave] {name} must have {length} elements, got {tuple(scale.shape)}"
        )
    if flat.dtype != torch.float32:
        flat = flat.to(torch.float32)
    return flat.contiguous()


def flydsl_1wave_gemm_a8(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    rt: int,
    ni: int,
) -> Tensor:
    """Run the 1-wave a8w8 ptpc GEMM; writes into ``Out`` and returns it.

    XQ: ``(M, K)`` fp8 e4m3. WQ: ``(N, K)`` fp8 e4m3 in ``shuffle_weight`` ``(16, 16)`` layout. x_scale: per-token
    fp32. w_scale: per-channel fp32. Out: ``(M, N)`` bf16 or fp16. M and N need not be multiples of the tile.
    """
    if XQ.dim() != 2 or WQ.dim() != 2:
        raise ValueError(
            f"[FlyDSL 1wave] A/B must be 2-D, got {tuple(XQ.shape)}, {tuple(WQ.shape)}"
        )
    if "float8" not in str(XQ.dtype) or "float8" not in str(WQ.dtype):
        raise ValueError("[FlyDSL 1wave] A/B must be fp8")
    if Out.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(
            f"[FlyDSL 1wave] only bf16 / fp16 output is supported, got {Out.dtype}"
        )
    M, K = XQ.shape
    N = WQ.shape[0]
    if K != WQ.shape[1]:
        raise ValueError(f"[FlyDSL 1wave] K mismatch: A.K={K} vs B.K={WQ.shape[1]}")
    if tuple(Out.shape) != (M, N):
        raise ValueError(
            f"[FlyDSL 1wave] Out must be ({M}, {N}), got {tuple(Out.shape)}"
        )
    if M == 0 or N == 0:
        return Out
    rt, ni = int(rt), int(ni)
    if not fits_shape(rt, ni, M, N, K):
        raise ValueError(
            f"[FlyDSL 1wave] {16 * rt}x{16 * ni} cannot run M={M} N={N} K={K}"
        )
    xq = XQ.contiguous()
    wq = WQ.contiguous()
    sa = _as_1d_fp32(x_scale, M, "x_scale")
    sb = _as_1d_fp32(w_scale, N, "w_scale")
    out_contig = Out.contiguous()
    n_mb = (M + 16 * rt - 1) // (16 * rt)
    # An operand the grid reads once is loaded non-temporally: B with one m-block, A with one column block.
    w_nt = n_mb == 1
    a_nt = N <= 16 * ni
    launcher = compile_1wave_gemm.lazy(N, K, rt, ni, Out.dtype, w_nt, a_nt)
    _run_compiled(
        launcher,
        xq.data_ptr(),
        wq.data_ptr(),
        sa.data_ptr(),
        sb.data_ptr(),
        out_contig.data_ptr(),
        M,
        n_mb,
        current_stream_arg(XQ.device),
    )
    if out_contig is not Out:
        Out.copy_(out_contig)
    # An AOT replay stands in for any arch: it keeps nothing.
    if os.environ.get("AITER_AOT_REPLAY") != "1":
        name = kernel_name(rt, ni)
        _BLOCK_ROWS[name] = 16 * rt
        _LAUNCHES[name, N, K, Out.dtype, XQ.device, w_nt] = (
            launcher,
            min((_I32_MAX - 1) // K, (_I32_MAX - 1) // (2 * (N + 16 * ni))) - 16 * rt,
        )
    return Out


def launch_1wave(XQ, WQ, x_scale, w_scale, Out, kernel_name) -> bool:
    """Launch a call like one ``flydsl_1wave_gemm_a8`` has launched before
    (same tile, N, K, output dtype and device) and return True; False when
    the call needs the checked path. A small-M launch is host bound, so this
    repeats only the checks the launch depends on."""
    block_rows = _BLOCK_ROWS.get(kernel_name)
    x_shape = XQ.shape
    w_shape = WQ.shape
    if block_rows is None or len(x_shape) != 2 or len(w_shape) != 2:
        return False
    M, K = x_shape
    N = w_shape[0]
    device = XQ.device
    known = _LAUNCHES.get((kernel_name, N, K, Out.dtype, device, M <= block_rows))
    if known is None:
        return False
    launcher, max_m = known
    if (
        w_shape[1] != K
        or not 0 < M <= max_m
        or Out.shape != (M, N)
        or XQ.dtype not in _FP8
        or WQ.dtype not in _FP8
        or x_scale.dtype is not torch.float32
        or w_scale.dtype is not torch.float32
        or x_scale.nelement() != M
        or w_scale.nelement() != N
        or WQ.device != device
        or Out.device != device
        or x_scale.device != device
        or w_scale.device != device
        or not XQ.is_contiguous()
        or not WQ.is_contiguous()
        or not Out.is_contiguous()
        or not x_scale.is_contiguous()
        or not w_scale.is_contiguous()
        or torch.cuda.current_device() != device.index
    ):
        return False
    _run_compiled(
        launcher,
        XQ.data_ptr(),
        WQ.data_ptr(),
        x_scale.data_ptr(),
        w_scale.data_ptr(),
        Out.data_ptr(),
        M,
        (M + block_rows - 1) // block_rows,
        current_stream_arg(device),
    )
    return True


def run_gemm_a8w8_bpreshuffle_1wave(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    kernel_name: str,
) -> Tensor:
    """Dispatch entry: decode a tuned 1wave kernelName and run the kernel."""
    tile = parse_1wave_kernel_name(kernel_name)
    if tile is None:
        raise ValueError(f"[FlyDSL 1wave] unrecognised kernelName: {kernel_name!r}")
    return flydsl_1wave_gemm_a8(XQ, WQ, x_scale, w_scale, Out, *tile)
