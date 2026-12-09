# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx950 FlyDSL per-token / per-channel GEMM, 1-wave LDS-free tiles: ``gemm_a8w8`` (row-major B, FP8 or signed
INT8) and ``gemm_a8w8_bpreshuffle`` (``shuffle_weight`` B, FP8).

The kernel is ``kernels/gemm_a8w8_1wave.py``.
"""

from __future__ import annotations

import functools
import os
import re

import torch
from torch import Tensor

from aiter.ops.flydsl.aot_launch import aot_factory
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, current_stream_arg

BLOCK_K = 128  # one v_mfma_f32_16x16x128_f8f6f4 step, or two v_mfma_i32_16x16x64_i8
# (row tiles, column tiles) of 16 the tuners offer, in kernel-id order. The grid reads a B tile once per m-block
# and an A tile once per column block.
TILES = ((1, 1), (1, 2), (1, 4), (1, 8), (2, 2), (2, 4), (4, 2), (4, 4))
_I32_MAX = 2**31
_FP8 = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
# kernel name -> (rows, columns) of a block, and (kernel name, preshuffled B, N, K, output dtype, device, grid
# class, scale dtype) -> (launcher, largest M of that launcher, int8 or None), of the launches this process has
# validated. launch_1wave serves them.
_BLOCK_ROWS: dict = {}
_LAUNCHES: dict = {}
# The grids that run the kernel with its load / MFMA groups fenced (kernel ``fence``): a wave bound by how far
# ahead its loads are issued gains, a wave bound by the loads the GPU serves pays for the fixed order. Fenced: at
# most _FENCE_WGS workgroups, a tile of more than one 16x16 block, more than _FENCE_STEPS K steps, and for a
# single m-block (every workgroup streams its own columns of B once) a B of at most _FENCE_B1 bytes.
_FENCE_WGS = 1024
_FENCE_STEPS = 8
_FENCE_B1 = 100 << 20


def _fenced(rt: int, ni: int, n_mb: int, nbg: int, N: int, K: int) -> bool:
    """Whether the launch of ``n_mb`` m-blocks by ``nbg`` column blocks runs the fenced kernel."""
    return (
        n_mb * nbg <= _FENCE_WGS
        and rt * ni > 1
        and K > 128 * _FENCE_STEPS
        and (n_mb > 1 or N * K <= _FENCE_B1)
    )


def _grid_class(n_mb: int, nbg: int) -> int:
    """The launchers of one (tile, N, K): 0 one m-block, 1 more m-blocks on a grid of at most _FENCE_WGS
    workgroups, 2 a larger grid (the other terms of ``_fenced`` are fixed by the tile, N and K).
    """
    if n_mb == 1:
        return 0
    return 1 if n_mb * nbg <= _FENCE_WGS else 2


def kernel_name(
    rt: int, ni: int, int8: bool = False, preshuffle_b: bool = False
) -> str:
    """kernelName of the ``16 rt x 16 ni`` tile."""
    q = "I8_I8" if int8 else "F8_F8"
    b = "bpreshuffle" if preshuffle_b else "a8w8"
    return f"flydsl_{b}_1w_{16 * rt}x{16 * ni}x{BLOCK_K}_{q}_B16"


# flydsl_{a8w8|bpreshuffle}_1w_{BM}x{BN}x{BK}_{QA}_{QW}_{OUT}
_KERNEL_NAME_RE = re.compile(
    r"^flydsl_(?P<b>a8w8|bpreshuffle)_1w_(?P<block_m>\d+)x(?P<block_n>\d+)x(?P<block_k>\d+)"
    r"_(?P<q>F8_F8|I8_I8)_B16$"
)


def parse_1wave_kernel_name(name: str) -> tuple[int, int, bool, bool] | None:
    """(row tiles, column tiles, INT8 operands, preshuffled B) of a 1-wave kernelName, or None."""
    m = _KERNEL_NAME_RE.fullmatch(name)
    if m is None or int(m["block_k"]) != BLOCK_K:
        return None
    block_m, block_n = int(m["block_m"]), int(m["block_n"])
    if block_m % 16 or block_n % 16 or not block_m or not block_n:
        return None
    int8, preshuffle_b = m["q"] == "I8_I8", m["b"] == "bpreshuffle"
    if int8 and preshuffle_b:
        return None
    return block_m // 16, block_n // 16, int8, preshuffle_b


def launcher_changes(kernel_name: str, N: int, K: int, low: int, high: int) -> list:
    """The M in (low, high] at which a call of this tile runs another launcher than at M - 1. The launcher follows
    the m-block count (the cache policy of B, the fence), and not monotonically: a fenced grid can lie between two
    that are not. A prebuild that samples a tuned row's range visits these M (``aiter/aot/flydsl``).
    """
    tile = parse_1wave_kernel_name(kernel_name)
    if tile is None or low >= high:
        return []
    rt, ni, _int8, preshuffle_b = tile
    rows = 16 * rt
    nbg = (N + 16 * ni - 1) // (16 * ni)

    def variant(n_mb: int) -> tuple:
        return (
            n_mb == 1 and (preshuffle_b or K < 512),
            not preshuffle_b and _fenced(rt, ni, n_mb, nbg, N, K),
        )

    first, top = (low + rows - 1) // rows, (high + rows - 1) // rows
    changes, last = [], variant(first)
    # the m-block counts at which a term of the variant can change
    for n_mb in sorted({2, _FENCE_WGS // nbg + 1}):
        if first < n_mb <= top and variant(n_mb) != last:
            changes.append((n_mb - 1) * rows + 1)
            last = variant(n_mb)
    return changes


def _big_out(rt: int, ni: int, M: int, N: int) -> bool:
    """Whether C (rows and columns padded to the tile) passes the 32-bit offsets of one buffer descriptor."""
    return (M + 16 * rt) * (N + 16 * ni) * 2 >= _I32_MAX


def fits_shape(
    rt: int, ni: int, M: int, N: int, K: int, preshuffle_b: bool = False
) -> bool:
    """Whether the ``16 rt x 16 ni`` tile can run this shape: whole 128-K steps, whole 4-column store groups (B in
    ``shuffle_weight`` 16-row groups when preshuffled), and the offsets of A, of B and of C (rows and columns padded
    to the tile) in 32 bits; with a row-major B only those of one m-block of C (``big_out``).
    """
    if M <= 0 or N <= 0 or K <= 0 or K % BLOCK_K or N % (16 if preshuffle_b else 4):
        return False
    padded_m = M + 16 * rt
    padded_n = N + 16 * ni
    c_rows = padded_m if preshuffle_b else 32 * rt
    return max(padded_m * K, padded_n * K, c_rows * padded_n * 2) < _I32_MAX


@aot_factory("gemm_a8w8_1wave")
@functools.lru_cache(maxsize=1024)
def compile_1wave_gemm(
    N: int,
    K: int,
    rt: int,
    ni: int,
    int8: bool,
    out_dtype: torch.dtype = torch.bfloat16,
    w_nt: bool = False,
    a_nt: bool = False,
    big_out: bool = False,
    s16: bool = False,
    preshuffle_b: bool = False,
    fence: bool = False,
):
    """Compile (and memoize) a 1-wave launcher for one (N, K)."""
    from .kernels.gemm_a8w8_1wave import compile_gemm_a8w8_1wave

    return compile_gemm_a8w8_1wave(
        RT=rt,
        NI=ni,
        N=N,
        K=K,
        out_bf16=out_dtype == torch.bfloat16,
        w_nt=w_nt,
        a_nt=a_nt,
        int8=int8,
        big_out=big_out,
        s16=s16,
        preshuffle_b=preshuffle_b,
        fence=fence,
    )


def _as_1d(scale: Tensor, length: int, name: str, dtype: torch.dtype) -> Tensor:
    """A ``(L,)`` / ``(L, 1)`` / ``(1, L)`` scale as contiguous 1-D ``dtype`` (no copy when it already is)."""
    flat = scale.reshape(-1)
    if flat.numel() != length:
        raise ValueError(
            f"[FlyDSL a8w8 1wave] {name} must have {length} elements, got {tuple(scale.shape)}"
        )
    if flat.dtype != dtype:
        flat = flat.to(dtype)
    return flat.contiguous()


def flydsl_1wave_gemm_a8w8(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    rt: int,
    ni: int,
    int8: bool,
    preshuffle_b: bool = False,
) -> Tensor:
    """Run the 1-wave per-token GEMM; writes into ``Out`` and returns it.

    XQ: ``(M, K)``, WQ: ``(N, K)``, both fp8 e4m3 or both int8 (``int8``); WQ row-major, or in the
    ``shuffle_weight`` ``(16, 16)`` layout with ``preshuffle_b`` (fp8 only). x_scale: per-token, w_scale:
    per-channel; fp32, or (row-major B) both of Out's dtype (the kernel then reads them as they are). Out: ``(M, N)``
    bf16 or fp16. M need not be a multiple of the tile; N needs whole 4-column groups (16-row groups when
    preshuffled).
    """
    if XQ.dim() != 2 or WQ.dim() != 2:
        raise ValueError(
            f"[FlyDSL a8w8 1wave] A/B must be 2-D, got {tuple(XQ.shape)}, {tuple(WQ.shape)}"
        )
    if int8:
        if XQ.dtype != torch.int8 or WQ.dtype != torch.int8:
            raise ValueError("[FlyDSL a8w8 1wave] an I8_I8 kernel needs int8 A and B")
    elif XQ.dtype not in _FP8 or WQ.dtype not in _FP8:
        raise ValueError("[FlyDSL a8w8 1wave] an F8_F8 kernel needs fp8 A and B")
    if Out.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(
            f"[FlyDSL a8w8 1wave] only bf16 / fp16 output is supported, got {Out.dtype}"
        )
    M, K = XQ.shape
    N = WQ.shape[0]
    if K != WQ.shape[1]:
        raise ValueError(
            f"[FlyDSL a8w8 1wave] K mismatch: A.K={K} vs B.K={WQ.shape[1]}"
        )
    if tuple(Out.shape) != (M, N):
        raise ValueError(
            f"[FlyDSL a8w8 1wave] Out must be ({M}, {N}), got {tuple(Out.shape)}"
        )
    if M == 0 or N == 0:
        return Out
    rt, ni, int8, preshuffle_b = int(rt), int(ni), bool(int8), bool(preshuffle_b)
    if not fits_shape(rt, ni, M, N, K, preshuffle_b):
        raise ValueError(
            f"[FlyDSL a8w8 1wave] {16 * rt}x{16 * ni} cannot run M={M} N={N} K={K}"
        )
    xq = XQ.contiguous()
    wq = WQ.contiguous()
    # like CK: fp32 scales, or (row-major B) scales of the output's dtype
    s16 = not preshuffle_b and x_scale.dtype == Out.dtype and w_scale.dtype == Out.dtype
    s_dtype = Out.dtype if s16 else torch.float32
    sa = _as_1d(x_scale, M, "x_scale", s_dtype)
    sb = _as_1d(w_scale, N, "w_scale", s_dtype)
    out_contig = Out.contiguous()
    n_mb = (M + 16 * rt - 1) // (16 * rt)
    # An operand the grid reads once is loaded non-temporally: A with one column block, B with one m-block and,
    # row-major, a short K. A long row of a row-major B is a stream the default cache policy serves faster than
    # non-temporal loads (measured on row-major B only: a preshuffled B keeps the non-temporal load at every K).
    w_nt = n_mb == 1 and (preshuffle_b or K < 512)
    a_nt = N <= 16 * ni
    big_out = _big_out(rt, ni, M, N)
    nbg = (N + 16 * ni - 1) // (16 * ni)
    # measured on row-major B only: a preshuffled B keeps the scheduler's order
    fence = not preshuffle_b and _fenced(rt, ni, n_mb, nbg, N, K)
    launcher = compile_1wave_gemm.lazy(
        N, K, rt, ni, int8, Out.dtype, w_nt, a_nt, big_out, s16, preshuffle_b, fence
    )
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
    # An AOT replay stands in for any arch: it keeps nothing. A launch whose C passes 2 GiB stays on this path.
    if os.environ.get("AITER_AOT_REPLAY") != "1" and not big_out:
        name = kernel_name(rt, ni, int8, preshuffle_b)
        _BLOCK_ROWS[name] = (16 * rt, 16 * ni)
        _LAUNCHES[
            name,
            preshuffle_b,
            N,
            K,
            Out.dtype,
            XQ.device,
            _grid_class(n_mb, nbg),
            s_dtype,
        ] = (
            launcher,
            min((_I32_MAX - 1) // K, (_I32_MAX - 1) // (2 * (N + 16 * ni))) - 16 * rt,
            torch.int8 if int8 else None,
        )
    return Out


def launch_1wave(XQ, WQ, x_scale, w_scale, Out, kernel_name, preshuffle_b) -> bool:
    """Launch a call like one ``flydsl_1wave_gemm_a8w8`` has launched before (same tile, B layout, N, K, output
    dtype and device) and return True; False when the call needs the checked path. A small-M launch is host bound,
    so this repeats only the checks the launch depends on."""
    block = _BLOCK_ROWS.get(kernel_name)
    x_shape = XQ.shape
    w_shape = WQ.shape
    if block is None or len(x_shape) != 2 or len(w_shape) != 2:
        return False
    block_rows, block_cols = block
    M, K = x_shape
    N = w_shape[0]
    device = XQ.device
    s_dtype = x_scale.dtype
    n_mb = (M + block_rows - 1) // block_rows
    known = _LAUNCHES.get(
        (
            kernel_name,
            preshuffle_b,
            N,
            K,
            Out.dtype,
            device,
            _grid_class(n_mb, (N + block_cols - 1) // block_cols),
            s_dtype,
        )
    )
    if known is None:
        return False
    launcher, max_m, q_dtype = known
    x_dtype = XQ.dtype
    if (
        w_shape[1] != K
        or not 0 < M <= max_m
        or Out.shape != (M, N)
        or (x_dtype is not q_dtype if q_dtype is not None else x_dtype not in _FP8)
        or (WQ.dtype is not q_dtype if q_dtype is not None else WQ.dtype not in _FP8)
        or w_scale.dtype is not s_dtype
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
        n_mb,
        current_stream_arg(device),
    )
    return True


def run_gemm_a8w8_1wave(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    kernel_name: str,
) -> Tensor:
    """Dispatch entry: decode a tuned 1-wave kernelName and run the kernel."""
    tile = parse_1wave_kernel_name(kernel_name)
    if tile is None:
        raise ValueError(
            f"[FlyDSL a8w8 1wave] unrecognised kernelName: {kernel_name!r}"
        )
    return flydsl_1wave_gemm_a8w8(XQ, WQ, x_scale, w_scale, Out, *tile)
