# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx950 MXFP8 decode linear: ``out = x @ W^T`` for a bf16 ``x`` [M, K] and an MXFP8 1x32 weight
((16, 16)-preshuffled e4m3 codes, e8m0 scales in ``shuffle_scale_a16w4`` order) at the decode rows
``config`` has: ``mxfp8_quant_shuffled`` writes the activation's codes in the weight's (16, 16) layout,
then ``mxfp8_gemm_decode`` reads both operands as contiguous 1 KB blocks. The rows are the
amd-kernels tuned decode rows of the MiniMax-M3.1 TP4 QKV (129-512 rows; up to 128 rows the fused
QKV front serves) and o_proj (33-512 rows)."""

import functools

import torch

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.kernels.mxfp8_gemm_decode import compile_mxfp8_gemm_decode
from aiter.ops.flydsl.kernels.mxfp8_quant_shuffled import compile_mxfp8_quant_shuffled
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

# (N, K) -> rows (M upper bound, tile_m, tile_n, K-waves, W cache modifier or None), first bound >= M decides;
# M below the shape's minimum has no row.
_ROWS = {
    (2560, 6144): (
        129,
        (
            (192, 64, 32, 4, None),
            (288, 96, 32, 4, None),
            (384, 64, 64, 3, None),
            (512, 64, 80, 3, 0),
        ),
    ),
    (6144, 2048): (
        33,
        (
            (48, 48, 32, 1, None),
            (64, 32, 48, 1, None),
            (80, 80, 32, 1, None),
            (96, 96, 32, 1, None),
            (128, 64, 48, 1, None),
            (160, 80, 48, 4, None),
            (192, 96, 48, 4, None),
            (256, 64, 96, 2, None),
            (320, 80, 96, 4, None),
            (384, 96, 96, 2, None),
            (448, 112, 96, 2, None),
            (512, 128, 96, 2, None),
        ),
    ),
}
MAX_ROWS = 512


def config(m: int, n: int, k: int):
    """(tile_m, tile_n, K-waves, W cache modifier) of the measured row for ``m`` rows of an N x K weight, or None."""
    entry = _ROWS.get((n, k))
    if entry is None or not entry[0] <= m <= MAX_ROWS:
        return None
    for upper, tile_m, tile_n, kw, w_cm in entry[1]:
        if m <= upper:
            return tile_m, tile_n, kw, w_cm
    return None


def supported(m: int, n: int, k: int) -> bool:
    """Whether ``mxfp8_decode_linear`` serves ``m`` rows of an N x K weight on this GPU (gfx950)."""
    return get_gfx_runtime() == "gfx950" and config(m, n, k) is not None


@functools.cache
def _gemm(n: int, k: int, cfg):
    tile_m, tile_n, kw, w_cm = cfg
    kwargs = {
        "N": n,
        "K": k,
        "RT": tile_m // 16,
        "NI": tile_n // 16,
        "KW": kw,
    }
    if w_cm is not None:
        kwargs["W_CM"] = w_cm
    return compile_mxfp8_gemm_decode(**kwargs)


def shuffle_weight_scale(weight_scale: torch.Tensor) -> torch.Tensor:
    """The weight's row-major e8m0 scales [N, K / 32] in the order this op reads (a new tensor)."""
    from aiter.ops.shuffle import shuffle_scale_a16w4

    return shuffle_scale_a16w4(weight_scale.view(torch.float8_e8m0fnu), 1, False)


def mxfp8_decode_linear(
    x: torch.Tensor,  # [M, K] bf16
    weight: torch.Tensor,  # [N, K] e4m3, shuffle_weight(layout=(16, 16))
    weight_scale: torch.Tensor,  # shuffle_weight_scale(row-major [N, K / 32] e8m0)
    out: torch.Tensor | None = None,  # [M, N] bf16
) -> torch.Tensor:
    """``x @ W^T`` in bf16 for a supported (M, N, K) on gfx950; raises ValueError otherwise."""
    if not (x.is_cuda and get_gfx_runtime() == "gfx950"):
        raise ValueError("mxfp8_decode_linear: gfx950 CUDA tensors only")
    m, k = x.shape
    n = weight.shape[0]
    cfg = config(m, n, k)
    if cfg is None:
        raise ValueError(f"mxfp8_decode_linear: no row for M={m} N={n} K={k}")
    if not (
        x.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.shape == (n, k)
        and weight.dtype == torch.float8_e4m3fn
        and weight.is_contiguous()
        and weight_scale.dtype in (torch.uint8, torch.float8_e8m0fnu)
        and weight_scale.numel() == n * (k // 32)
        and weight_scale.is_contiguous()
        and weight.device == x.device
        and weight_scale.device == x.device
    ):
        raise ValueError(
            "mxfp8_decode_linear: needs contiguous bf16 x [M, K], float8_e4m3fn W [N, K] and "
            "N * K / 32 e8m0 (or uint8) scales, all on x's device"
        )
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    elif not (
        out.shape == (m, n)
        and out.dtype == torch.bfloat16
        and out.is_contiguous()
        and out.device == x.device
    ):
        raise ValueError(
            "mxfp8_decode_linear: out must be contiguous bf16 [M, N] on x's device"
        )
    tile_m = cfg[0]
    rows = -(-m // tile_m) * tile_m
    srows = -(-rows // 32) * 32
    codes = torch.empty((rows, k), dtype=torch.uint8, device=x.device)
    scales = torch.empty((srows, k // 32), dtype=torch.uint8, device=x.device)
    stream = torch.cuda.current_stream(x.device)
    n_tiles = (srows // 32) * (k // 256)
    with torch.cuda.device(x.device):
        _run_compiled(
            compile_mxfp8_quant_shuffled(K=k),
            x.data_ptr(),
            codes.data_ptr(),
            scales.data_ptr(),
            m,
            rows,
            n_tiles,
            n_tiles,
            stream,
            specialization_key=x.device,
        )
        exe = _gemm(n, k, cfg)
        n_mb = rows // tile_m
        _run_compiled(
            exe,
            codes.data_ptr(),
            weight.data_ptr(),
            out.data_ptr(),
            scales.data_ptr(),
            weight_scale.data_ptr(),
            m,
            scales.numel(),
            n_mb,
            n_mb * (n // cfg[1]),
            stream,
            specialization_key=x.device,
        )
    return out


def warmup(
    weight: torch.Tensor, weight_scale: torch.Tensor, max_rows: int = MAX_ROWS
) -> None:
    """Compile (and run once) every row of this weight's shape up to ``max_rows`` rows: a CUDA graph capture
    must not compile."""
    n, k = weight.shape
    entry = _ROWS.get((n, k))
    if entry is None:
        return
    for upper, *_ in entry[1]:
        m = min(upper, max_rows)
        if m < entry[0]:
            continue
        x = torch.zeros((m, k), dtype=torch.bfloat16, device=weight.device)
        mxfp8_decode_linear(x, weight, weight_scale)
        if upper >= max_rows:
            break
