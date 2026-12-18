# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""SwiGLU on the 8-wave a8w8 ptpc GEMM (gfx950): the gate-up GEMM of a SwiGLU
feed-forward and its activation in one kernel, from fp8 inputs to a bf16
output. Launches go through the AOT cache ``gemm_a8w8_fp8_8wave_swiglu``."""

from __future__ import annotations

import functools

import torch
from torch import Tensor

from aiter.aot.flydsl.aot_launch import aot_factory
from aiter.aot.flydsl.call_warm_up import replayed_entry
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.gemm_a8w8_bpreshuffle_8wave import (
    _as_1d_fp32,
    _as_i8,
    _validate,
)

BLOCK_MS = (128, 256)
BLOCK_N = 256
# Buffer descriptors hold 32-bit byte counts and the kernel indexes them with
# signed 32-bit offsets: each buffer it addresses must hold fewer than 2**31
# bytes.
_I32_MAX = 2**31

_run_compiled = None
_fx = None


def _lazy_import() -> None:
    """The launch helpers. Only the factory imports the kernel module, so a
    launch that the AOT cache serves does not."""
    global _run_compiled, _fx
    if _run_compiled is not None:
        return
    import flydsl.expr as fx_mod

    from .kernels.tensor_shim import _run_compiled as run_compiled

    _run_compiled = run_compiled
    _fx = fx_mod


def check_buffer_sizes(M: int, N: int, K: int) -> None:
    """Raise ValueError unless each buffer the kernel addresses holds fewer
    than 2**31 bytes: A (M, K) and B (N, K) fp8, and C (M, N/2) bf16, M * N
    bytes."""
    for name, nbytes in (("A", M * K), ("B", N * K), ("C", M * N)):
        if nbytes >= _I32_MAX:
            raise ValueError(
                f"[FlyDSL 8wave swiglu] {name} would hold {nbytes} B (M={M} N={N} "
                f"K={K}): 32-bit buffer offsets reach 2**31 - 1"
            )


@aot_factory("gemm_a8w8_fp8_8wave_swiglu")
@functools.lru_cache(maxsize=256)
def compile_8wave_gemm_swiglu(
    device: torch.device, K: int, block_m: int, waves_per_eu: int, xcd_swizzle: int
):
    """The launcher of one configuration for ``device``, the current one. The
    device keeps one launcher per device on the JIT path; an AOT entry serves
    every device."""
    from .kernels.gemm_a8w8_8wave_swiglu import compile_fp8_gemm_8w_swiglu

    return compile_fp8_gemm_8w_swiglu(
        K=K,
        BLOCK_M=block_m,
        BLOCK_N=BLOCK_N,
        b_preshuffled=True,
        waves_per_eu=waves_per_eu,
        xcd_swizzle=xcd_swizzle,
    )


@replayed_entry("gemm_a8w8_8wave_swiglu", tokens=("XQ", "x_scale", "out"))
def flydsl_8wave_gemm_a8_swiglu(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    out: Tensor | None = None,
    *,
    block_m: int = 256,
    block_n: int = 256,
    waves_per_eu: int = 2,
    xcd_swizzle: int = 4,
) -> Tensor:
    """silu(G) * U of the a8w8 ptpc GEMM, G and U the gate and up halves, as
    an (M, N/2) bf16 tensor.

    XQ: (M, K) fp8 e4m3fn, x_scale its per-token fp32 scale ((M,) or (M, 1)).
    WQ: (N, K) fp8 e4m3fn gate-up weight in ``shuffle_weight`` (16, 16) layout,
    gate rows [0, N/2) first, up rows [N/2, N), as ``silu_and_mul`` reads them;
    w_scale its per-channel fp32 scale (N elements).
    G[m, n] = (XQ @ WQ[n].T)[m] * x_scale[m] * w_scale[n], U likewise with
    WQ[N/2 + n] and w_scale[N/2 + n].
    ``block_m`` is 128 or 256, ``block_n`` 256; ``waves_per_eu`` (at least 1)
    and ``xcd_swizzle`` (0: none) are hints as in ``flydsl_8wave_gemm_a8``.

    For an fp8 down GEMM, quantize the result per token, for example with
    ``aiter.get_hip_quant(aiter.QuantType.per_Token)(y, quant_dtype=dtypes.fp8)``
    (that quant's default output is int8).

    ``out`` may be given (contiguous (M, N/2) bf16); otherwise it is
    allocated. No state is kept between calls besides the compiled launchers,
    keyed by configuration and device.
    """
    gfx = get_gfx_runtime()
    if gfx != "gfx950":
        raise ValueError(f"[FlyDSL 8wave swiglu] requires gfx950, got {gfx}")
    if XQ.dim() != 2 or WQ.dim() != 2:
        raise ValueError(
            f"[FlyDSL 8wave swiglu] A/B must be 2-D, got {tuple(XQ.shape)}, {tuple(WQ.shape)}"
        )
    if XQ.dtype != torch.float8_e4m3fn or WQ.dtype != torch.float8_e4m3fn:
        raise ValueError(
            f"[FlyDSL 8wave swiglu] A/B must be float8_e4m3fn, got {XQ.dtype}, {WQ.dtype}"
        )
    if XQ.device.type != "cuda":
        raise ValueError(f"[FlyDSL 8wave swiglu] XQ must be on a GPU, got {XQ.device}")
    for name, t in (
        ("WQ", WQ),
        ("x_scale", x_scale),
        ("w_scale", w_scale),
        ("out", out),
    ):
        if t is not None and t.device != XQ.device:
            raise ValueError(
                f"[FlyDSL 8wave swiglu] {name} is on {t.device}, XQ on {XQ.device}"
            )
    M, K = XQ.shape
    N = WQ.shape[0]
    if K != WQ.shape[1]:
        raise ValueError(
            f"[FlyDSL 8wave swiglu] K mismatch: A.K={K} vs B.K={WQ.shape[1]}"
        )
    if N % 2:
        raise ValueError(
            f"[FlyDSL 8wave swiglu] N must be even (gate and up halves), got {N}"
        )
    n_out = N // 2
    if n_out <= 0 or n_out % 16:
        raise ValueError(
            f"[FlyDSL 8wave swiglu] N/2={n_out} must be a positive multiple of 16"
        )
    if block_m not in BLOCK_MS:
        raise ValueError(
            f"[FlyDSL 8wave swiglu] block_m must be one of {BLOCK_MS}, got {block_m}"
        )
    if block_n != BLOCK_N:
        raise ValueError(
            f"[FlyDSL 8wave swiglu] block_n must be {BLOCK_N}, got {block_n}"
        )
    _validate(K=K, block_m=block_m, block_n=block_n, waves_per_eu=waves_per_eu)
    check_buffer_sizes(M, N, K)
    sa = _as_1d_fp32(x_scale, M, "x_scale")
    sb = _as_1d_fp32(w_scale, N, "w_scale")

    if out is None:
        out = torch.empty((M, n_out), dtype=torch.bfloat16, device=XQ.device)
    elif (
        tuple(out.shape) != (M, n_out)
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
    ):
        raise ValueError(
            f"[FlyDSL 8wave swiglu] out must be contiguous ({M}, {n_out}) torch.bfloat16, "
            f"got {tuple(out.shape)} {out.dtype}"
            + ("" if out.is_contiguous() else ", not contiguous")
        )
    if M == 0:
        return out

    args = (XQ, WQ, sa, sb, out, int(block_m), int(waves_per_eu), int(xcd_swizzle))
    if XQ.device.index != torch.cuda.current_device():
        # A JIT launcher is compiled for, and launches on, the current device.
        with torch.cuda.device(XQ.device):
            return _launch(*args)
    return _launch(*args)


def _launch(XQ, WQ, sa, sb, out, block_m, waves_per_eu, xcd_swizzle):
    """One launch on the current device, through the AOT cache."""
    _lazy_import()
    M, K = XQ.shape
    device = torch.device("cuda", torch.cuda.current_device())
    _run_compiled(
        compile_8wave_gemm_swiglu.lazy(device, K, block_m, waves_per_eu, xcd_swizzle),
        _as_i8(XQ.contiguous()).view(-1),
        _as_i8(WQ.contiguous()).view(-1),
        out.view(-1),
        sa,
        sb,
        M,
        out.shape[1],
        _fx.Stream(torch.cuda.current_stream(device)),
    )
    return out
