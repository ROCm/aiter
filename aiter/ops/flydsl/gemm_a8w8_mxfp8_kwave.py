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

from .aot_launch import aot_factory

NAME_PREFIX = "flydsl_mxfp8_kw"
SCALE_GROUP = 32
_I32_MAX = 2**31
# flydsl_mxfp8_kw_{BM}x{BN}_kw{KW}_d{D}_{QA}_{QW}_{OUT}
_KERNEL_NAME_RE = re.compile(
    rf"^{NAME_PREFIX}_(?P<bm>\d+)x(?P<bn>\d+)_kw(?P<kw>\d+)_d(?P<d>\d+)_"
    r"(?P<qa>[A-Z0-9]+)_(?P<qw>[A-Z0-9]+)_(?P<out>[A-Z0-9]+)$"
)


def make_mxfp8_kwave_kernel_name(block_m: int, block_n: int, kw: int, d: int) -> str:
    return f"{NAME_PREFIX}_{block_m}x{block_n}_kw{kw}_d{d}_F8_F8_B16"


def parse_mxfp8_kwave_kernel_name(name: str) -> dict | None:
    """Parse a ``flydsl_mxfp8_kw_`` kernelName into its config dict, or None."""
    m = _KERNEL_NAME_RE.fullmatch(name)
    if m is None or m["bm"] == "0" or int(m["bm"]) % 16 or int(m["bn"]) % 16:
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
    met, 32-bit offsets (byte offsets of A, its scales and the bf16 output)."""
    from .kernels.mxfp8_gemm_kwave_decode import config_ok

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


def flydsl_mxfp8_kwave_gemm(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    *,
    block_m: int,
    block_n: int,
    k_waves: int,
    depth: int,
) -> Tensor:
    """Run the K-wave mxfp8 GEMM; writes into the contiguous bf16 ``Out`` and returns it.

    XQ ``(M, K)`` fp8 e4m3 row-major; WQ ``(N, K)`` fp8 e4m3 in ``shuffle_weight``
    ``(16, 16)`` layout; x_scale ``[M, K/32]`` and w_scale ``[N, K/32]`` (1x32) or
    ``[N/32, K/32]`` (32x32) e8m0, row-major and unshuffled. The first call with a given 1x32
    w_scale tensor shuffles it (warm it before a CUDA-graph capture)."""
    from .gemm_a8w8_mxfp8_4wave import _w_scale_shuffled
    from .kernels.tensor_shim import _run_compiled, current_stream_arg

    M, K = int(XQ.shape[0]), int(XQ.shape[1])
    N = int(WQ.shape[0])
    cfg = {"block_m": block_m, "block_n": block_n, "k_waves": k_waves, "depth": depth}
    if XQ.dim() != 2 or WQ.dim() != 2 or int(WQ.shape[1]) != K:
        raise ValueError(
            f"[FlyDSL mxfp8 kwave] shapes A {tuple(XQ.shape)}, B {tuple(WQ.shape)}"
        )
    if XQ.element_size() != 1 or WQ.element_size() != 1:
        raise ValueError("[FlyDSL mxfp8 kwave] A/B must be 1-byte fp8 storage")
    if (
        Out.dtype != torch.bfloat16
        or not Out.is_contiguous()
        or tuple(Out.shape) != (M, N)
    ):
        raise ValueError(
            "[FlyDSL mxfp8 kwave] Out must be a contiguous (M, N) bf16 tensor"
        )
    if not fits_shape(M, N, K, cfg):
        raise ValueError(f"[FlyDSL mxfp8 kwave] M={M} N={N} K={K} does not fit {cfg}")
    w32 = tuple(w_scale.shape) == (N // SCALE_GROUP, K // SCALE_GROUP)
    for name, t, shape in (
        ("x_scale", x_scale, (M, K // SCALE_GROUP)),
        ("w_scale", w_scale, (N // SCALE_GROUP if w32 else N, K // SCALE_GROUP)),
    ):
        if tuple(t.shape) != shape or t.element_size() != 1 or not t.is_contiguous():
            raise ValueError(
                f"[FlyDSL mxfp8 kwave] {name} must be a contiguous {shape} e8m0 tensor, "
                f"got {tuple(t.shape)}"
            )
    for t in (WQ, x_scale, w_scale, Out):
        if t.device != XQ.device:
            raise ValueError("[FlyDSL mxfp8 kwave] every operand must be on A's device")

    with torch.cuda.device(XQ.device):
        ws = w_scale.view(torch.uint8).view(-1) if w32 else _w_scale_shuffled(w_scale)
        n_mb = -(-M // block_m)
        _run_compiled(
            compile_mxfp8_kwave_gemm.lazy(N=N, K=K, w32=w32, **cfg),
            XQ.contiguous().view(torch.int8).view(-1),
            WQ.contiguous().view(torch.int8).view(-1),
            Out.view(-1),
            x_scale.view(torch.uint8).view(-1),
            ws,
            M,
            n_mb * (N // block_n),
            current_stream_arg(XQ.device),
            specialization_key=XQ.device,
        )
    return Out


def run_gemm_a8w8_mxfp8_kwave(
    XQ: Tensor,
    WQ: Tensor,
    x_scale: Tensor,
    w_scale: Tensor,
    Out: Tensor,
    kernel_name: str,
    w_scale_block: str = "1x32",
) -> Tensor:
    """Dispatch entry: decode a tuned ``flydsl_mxfp8_kw_`` kernelName and run the kernel."""
    cfg = parse_mxfp8_kwave_kernel_name(kernel_name)
    if cfg is None:
        raise ValueError(
            f"[FlyDSL mxfp8 kwave] unrecognised kernelName: {kernel_name!r}"
        )
    if w_scale_block not in ("1x32", "32x32"):
        raise ValueError(
            f"[FlyDSL mxfp8 kwave] reads a 1x32 or 32x32 w_scale, got {w_scale_block!r}"
        )
    out_c = (
        Out
        if Out.is_contiguous()
        else torch.empty_like(Out, memory_format=torch.contiguous_format)
    )
    flydsl_mxfp8_kwave_gemm(XQ, WQ, x_scale, w_scale, out_c, **cfg)
    if out_c is not Out:
        Out.copy_(out_c)
    return Out
