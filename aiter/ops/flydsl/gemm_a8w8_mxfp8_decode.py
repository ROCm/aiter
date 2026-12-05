# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx950 decode MXFP8 GEMM (``kernels/mxfp8_gemm_decode.py``) as a tuned backend of
``gemm_a8w8_blockscale``'s mxscale path: a row's kernelName (``make_kernel_name``) picks the
tile, ``run_gemm_a8w8_mxfp8_decode`` runs it on the path's operands (row-major codes and 1x32
e8m0 scales, a (16, 16)-preshuffled weight, bf16 out)."""

from __future__ import annotations

import functools
import re

import torch

NAME_PREFIX = "flydsl_mxfp8_dec"
_NAME_RE = re.compile(rf"^{NAME_PREFIX}_(\d+)x(\d+)_kw(\d+)_wcm(\d)$")
_I32_MAX = 1 << 31


def make_kernel_name(tile_m: int, tile_n: int, kw: int, w_cm: int) -> str:
    return f"{NAME_PREFIX}_{tile_m}x{tile_n}_kw{kw}_wcm{w_cm}"


def parse_kernel_name(name: str) -> dict | None:
    m = _NAME_RE.match(str(name))
    if m is None:
        return None
    tile_m, tile_n, kw, w_cm = map(int, m.groups())
    return {"tile_m": tile_m, "tile_n": tile_n, "kw": kw, "w_cm": w_cm}


def fits_shape(cfg: dict, M: int, N: int, K: int) -> bool:
    """Whether the tile of ``cfg`` (``parse_kernel_name``) compiles for N x K and runs M rows:
    whole 16-row / 16-column tiles, an even count of 128-K steps per K-wave, its operands in
    flight within the VGPR budget, the K-reduce scratch in the LDS, 32-bit buffer offsets.
    """
    from .kernels.mxfp8_gemm_decode import _lookahead

    tile_m, tile_n, kw = cfg["tile_m"], cfg["tile_n"], cfg["kw"]
    if (
        tile_m % 16
        or tile_n % 16
        or N % tile_n
        or K % 256
        or cfg["w_cm"] not in (0, 1, 2)
    ):
        return False
    steps = K // 128
    if steps % kw or (steps // kw) % 2:
        return False
    rt, ni = tile_m // 16, tile_n // 16
    if kw * rt * ni * 1024 > 160 * 1024:
        return False
    try:
        _lookahead(
            steps // kw, rt, ni, (rt + 1) // 2 * 4, (ni if ni % 2 else ni // 2) * 4
        )
    except AssertionError:
        return False
    return 0 < M and M * K < _I32_MAX and N * K < _I32_MAX and M * N * 2 < _I32_MAX


@functools.cache
def _compile(n: int, k: int, tile_m: int, tile_n: int, kw: int, w_cm: int):
    from .kernels.mxfp8_gemm_decode import compile_mxfp8_gemm_decode

    return compile_mxfp8_gemm_decode(
        N=n, K=k, RT=tile_m // 16, NI=tile_n // 16, KW=kw, W_CM=w_cm
    )


def run_gemm_a8w8_mxfp8_decode(XQ, WQ, x_scale, w_scale, Out, kernel_name):
    """``Out = (XQ * x_scale) @ (WQ * w_scale)^T`` with the tile of ``kernel_name``. XQ [M, K]
    fp8 row-major, x_scale [M, K / 32] e8m0 row-major; WQ [N, K] fp8
    ``shuffle_weight(., (16, 16))``, w_scale [N, K / 32] e8m0 row-major; Out [M, N] bf16. All
    contiguous on one device."""
    from aiter.jit.utils.chip_info import get_gfx_runtime

    from .kernels.tensor_shim import _run_compiled, check_e8m0, current_stream_arg

    owner = "FlyDSL gfx950 mxfp8 decode"
    if get_gfx_runtime() != "gfx950":
        raise RuntimeError(f"[{owner}] gfx950 only (scaled fp8 MFMA)")
    cfg = parse_kernel_name(kernel_name)
    m, k = XQ.shape
    n = WQ.shape[0]
    if cfg is None or not fits_shape(cfg, m, n, k):
        raise ValueError(f"[{owner}] {kernel_name!r} does not run M={m} N={n} K={k}")
    for name, t in (("XQ", XQ), ("WQ", WQ), ("Out", Out), ("x_scale", x_scale)):
        if not t.is_contiguous() or t.device != XQ.device:
            raise RuntimeError(f"[{owner}] {name} must be contiguous on XQ's device")
    if w_scale.device != XQ.device:
        raise RuntimeError(f"[{owner}] w_scale must be on XQ's device")
    e4m3 = torch.float8_e4m3fn
    if XQ.dtype != e4m3 or WQ.dtype != e4m3 or WQ.shape != (n, k):
        raise RuntimeError(f"[{owner}] XQ [M, K] / WQ [N, K] must be float8_e4m3fn")
    if Out.shape != (m, n) or Out.dtype != torch.bfloat16:
        raise RuntimeError(f"[{owner}] Out must be bf16 [M, N]")
    check_e8m0(x_scale, "x_scale", owner, (m, k // 32))
    check_e8m0(w_scale, "w_scale", owner, (n, k // 32))
    exe = _compile(n, k, cfg["tile_m"], cfg["tile_n"], cfg["kw"], cfg["w_cm"])
    n_mb = -(-m // cfg["tile_m"])
    _run_compiled(
        exe,
        XQ.data_ptr(),
        WQ.data_ptr(),
        Out.data_ptr(),
        x_scale.data_ptr(),
        w_scale.data_ptr(),
        m,
        x_scale.numel(),
        n_mb,
        n_mb * (n // cfg["tile_n"]),
        current_stream_arg(XQ.device),
        specialization_key=XQ.device,
    )
    return Out
