# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""K-wave decode backend for the FlyDSL mxfp8 (1x32 / 32x32 e8m0) bpreshuffle GEMM on gfx950.

The kernel (``kernels/mxfp8_gemm_kwave_decode.py``) splits K over the waves of a workgroup
and adds their partial sums in LDS: a decode-size GEMM gets the parallelism of a split-K
without the fp32 workspace and the reduce launch. Same operands as the mxpsh / 8-wave /
4-wave backends: row-major fp8 A and row-major e8m0 x_scale (read as is), WQ in
``shuffle_weight(.., (16, 16))``, w_scale row-major 32x32 [N / 32, K / 32] (read as is) or
1x32 [N, K / 32] (brought into ``shuffle_scale_a16w4`` order once per scale tensor, the
4-wave backend's cache).
"""

from __future__ import annotations

import functools
import re

import torch
from torch import Tensor

from aiter.aot.flydsl.aot_launch import aot_factory

NAME_PREFIX = "flydsl_mxfp8_kw"
SCALE_GROUP = 32
_I32_MAX = 2**31
# flydsl_mxfp8_kw_{BM}x{BN}_kw{KW}_d{D}_{QA}_{QW}_{OUT}
_KERNEL_NAME_RE = re.compile(
    rf"^{NAME_PREFIX}_(?P<bm>\d+)x(?P<bn>\d+)_kw(?P<kw>\d+)_d(?P<d>\d+)_"
    r"(?P<qa>[A-Z0-9]+)_(?P<qw>[A-Z0-9]+)_(?P<out>[A-Z0-9]+)$"
)


def _tile_ok(block_m: int, block_n: int) -> bool:
    """Whole 16x16 MFMA tiles: the kernel floors block_m / block_n to them while the
    launch grid counts block_m rows per tile, so another size leaves rows unwritten."""
    return block_m > 0 and block_n > 0 and not block_m % 16 and not block_n % 16


def make_mxfp8_kwave_kernel_name(block_m: int, block_n: int, kw: int, d: int) -> str:
    return f"{NAME_PREFIX}_{block_m}x{block_n}_kw{kw}_d{d}_F8_F8_B16"


def parse_mxfp8_kwave_kernel_name(name: str) -> dict | None:
    """Parse a ``flydsl_mxfp8_kw_`` kernelName into its config dict, or None."""
    m = _KERNEL_NAME_RE.fullmatch(name)
    if m is None or not _tile_ok(int(m["bm"]), int(m["bn"])):
        return None
    if (m["qa"], m["qw"], m["out"]) != ("F8", "F8", "B16"):
        return None
    return {
        "block_m": int(m["bm"]),
        "block_n": int(m["bn"]),
        "k_waves": int(m["kw"]),
        "depth": int(m["d"]),
    }


def fits_shape(M: int, N: int, K: int, cfg: dict) -> bool:
    """The kernel's shape contract for one configuration: N whole tiles (no column guard)
    and whole 32-column scale groups, K whole 256-K blocks per K-wave with the LDS budget
    met, 32-bit offsets (byte offsets of A, its scales and the bf16 output); tiles of
    whole 16x16 MFMA tiles."""
    from .kernels.mxfp8_gemm_kwave_decode import config_ok

    if not _tile_ok(cfg["block_m"], cfg["block_n"]):
        return False
    rt, ni = cfg["block_m"] // 16, cfg["block_n"] // 16
    if M <= 0 or N <= 0 or N % cfg["block_n"] or N % 32:
        return False
    if not config_ok(K, rt, ni, cfg["k_waves"], cfg["depth"]):
        return False
    return M * K < _I32_MAX and M * N * 2 < _I32_MAX and N * K < _I32_MAX


@aot_factory("gemm_a8w8_mxfp8_kwave")
@functools.lru_cache(maxsize=256)
def compile_mxfp8_kwave_gemm(
    *, N: int, K: int, block_m: int, block_n: int, k_waves: int, depth: int, w32: bool
):
    from .kernels.mxfp8_gemm_kwave_decode import compile_mxfp8_gemm_kwave
    from .kernels.tensor_shim import set_kernarg_preload

    return set_kernarg_preload(
        compile_mxfp8_gemm_kwave(
            N=N,
            K=K,
            RT=block_m // 16,
            NI=block_n // 16,
            KW=k_waves,
            D=depth,
            w32=bool(w32),
        ),
        16,
    )


_CFG_KEYS = ("block_m", "block_n", "k_waves", "depth")


@functools.lru_cache(maxsize=256)
def _nk_plan(
    kernel_name: str, w_scale_block: str, b_shape: tuple, w_scale_shape: tuple, dtypes
) -> tuple | None:
    """kwave_plan's part that does not depend on M, cached per (row, B, w_scale) so new
    eager M values do not churn it: the name, the w_scale block, ``fits_shape`` at M = 1
    (M enters it only through M > 0 and the two 32-bit bounds kwave_plan checks), B
    2-D, 1-byte storage and the w_scale shape."""
    if w_scale_block not in ("1x32", "32x32"):
        return None
    cfg = parse_mxfp8_kwave_kernel_name(kernel_name)
    if cfg is None:
        return None
    if len(b_shape) != 2:
        raise ValueError(f"[FlyDSL mxfp8 kwave] B must be 2-D, got {tuple(b_shape)}")
    N, K = b_shape
    if not fits_shape(1, N, K, cfg):
        return None
    if any(dt.itemsize != 1 for dt in dtypes):
        raise ValueError(f"[FlyDSL mxfp8 kwave] operands must be 1-byte, got {dtypes}")
    w_rows = N // SCALE_GROUP if w_scale_block == "32x32" else N
    if tuple(w_scale_shape) != (w_rows, K // SCALE_GROUP):
        raise ValueError(
            f"[FlyDSL mxfp8 kwave] a {w_scale_block} w_scale is "
            f"{(w_rows, K // SCALE_GROUP)}, got {tuple(w_scale_shape)}"
        )
    return tuple(cfg[k] for k in _CFG_KEYS)


def kwave_plan(
    kernel_name: str,
    w_scale_block: str,
    a_shape: tuple,
    b_shape: tuple,
    x_scale_shape: tuple,
    w_scale_shape: tuple,
    dtypes: tuple,
) -> tuple | None:
    """The (block_m, block_n, k_waves, depth) a tuned ``flydsl_mxfp8_kw_`` kernelName
    runs A ``[M, K]`` x B ``[N, K]`` with, or None where it does not: the name does not
    parse, the w_scale block is neither 1x32 nor 32x32, or the shape is outside
    ``fits_shape`` (a padded-M lookup can hand a row to an M it does not take). Raises
    ValueError for operands the kernel would read wrong: A / B not 2-D with one K,
    storage other than 1 byte (``dtypes`` of A, B, x_scale, w_scale), scales not of
    the declared shapes. The M-free part is cached (``_nk_plan``); per call only M's
    bounds and the A / x_scale shapes, a few integer compares."""
    plan = _nk_plan(kernel_name, w_scale_block, b_shape, w_scale_shape, dtypes)
    if plan is None:
        return None
    N, K = b_shape
    if len(a_shape) != 2 or a_shape[1] != K:
        raise ValueError(
            f"[FlyDSL mxfp8 kwave] shapes A {tuple(a_shape)}, B {tuple(b_shape)}"
        )
    M = a_shape[0]
    if M <= 0 or M * K >= _I32_MAX or M * N * 2 >= _I32_MAX:
        return None
    if tuple(x_scale_shape) != (M, K // SCALE_GROUP):
        raise ValueError(
            f"[FlyDSL mxfp8 kwave] x_scale {tuple(x_scale_shape)}: expected "
            f"{(M, K // SCALE_GROUP)}"
        )
    return plan


def _launch(XQ, WQ, x_scale, w_scale, Out, plan: tuple, w32: bool) -> None:
    """Launch with operands already checked against ``plan`` (no validation here)."""
    from .gemm_a8w8_mxfp8_4wave import _w_scale_shuffled
    from .kernels.tensor_shim import _run_compiled, current_stream_arg

    block_m, block_n, k_waves, depth = plan
    M, K = int(XQ.shape[0]), int(XQ.shape[1])
    N = int(WQ.shape[0])
    with torch.cuda.device(XQ.device):
        ws = w_scale.view(torch.uint8).view(-1) if w32 else _w_scale_shuffled(w_scale)
        _run_compiled(
            compile_mxfp8_kwave_gemm.lazy(
                N=N,
                K=K,
                w32=w32,
                block_m=block_m,
                block_n=block_n,
                k_waves=k_waves,
                depth=depth,
            ),
            XQ.contiguous().view(torch.int8).view(-1),
            WQ.contiguous().view(torch.int8).view(-1),
            Out.view(-1),
            x_scale.view(torch.uint8).view(-1),
            ws,
            M,
            -(-M // block_m) * (N // block_n),
            current_stream_arg(XQ.device),
            specialization_key=XQ.device,
        )


def run_gemm_a8w8_mxfp8_kwave(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    plan: tuple,
    w_scale_block: str,
) -> Tensor:
    """Run the K-wave GEMM into the bf16 ``Out`` ``[M, N]`` and return it, with the
    :func:`kwave_plan` the dispatcher looked up for these operands (it checked their
    shapes and storage). XQ ``(M, K)`` fp8 row-major; WQ ``(N, K)`` fp8 in
    ``shuffle_weight(.., (16, 16))`` layout; x_scale ``[M, K/32]`` and w_scale
    ``[N, K/32]`` (1x32) or ``[N/32, K/32]`` (32x32) e8m0, row-major, unshuffled and
    contiguous. The first call with a given 1x32 w_scale shuffles it (warm it before a
    CUDA-graph capture). Out's shape is the public op's check; a non-contiguous Out
    runs into a contiguous copy. Per call only what the plan cannot key: devices and
    contiguity."""
    dev = XQ.device
    if WQ.device != dev or x_scale.device != dev or w_scale.device != dev:
        raise ValueError("[FlyDSL mxfp8 kwave] every operand must be on A's device")
    if Out.device != dev:
        raise ValueError("[FlyDSL mxfp8 kwave] Out must be on A's device")
    # a strided 1x32 w_scale would be copied, then shuffled and cached by its address,
    # on every call (as the 4-wave backend, read them contiguous only)
    if not x_scale.is_contiguous() or not w_scale.is_contiguous():
        raise ValueError("[FlyDSL mxfp8 kwave] x_scale / w_scale must be contiguous")
    out_c = (
        Out
        if Out.is_contiguous()
        else torch.empty_like(Out, memory_format=torch.contiguous_format)
    )
    _launch(XQ, WQ, x_scale, w_scale, out_c, plan, w_scale_block == "32x32")
    if out_c is not Out:
        Out.copy_(out_c)
    return Out
