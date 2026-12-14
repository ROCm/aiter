# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MXFP8 (1x32 e8m0 scales) bpreshuffle GEMM.

Runs every tuned (M, N, K) of this arch by default (an untuned gfx950 falls
back to a default shape list), or the shapes given by -mnk, through
gemm_a8w8_mxfp8_bpreshuffle and checks it against an fp32 reference.

Both gfx950 and gfx1250 read row-major x_scale [M, K/32]. gfx950 reads
row-major w_scale [N, K/32]; gfx1250 reads 32x4 shuffled w_scale, as laid out
by shuffle_mxfp8_bpreshuffle_scale (whose layout test_w_scale_layout checks).

gfx950 also checks two backends of the FlyDSL dispatcher (run_gemm_a8w8_mxfp8_gfx950)
on an injected kernelName, independent of the tuned tables:
- the K-wave decode GEMM (flydsl_mxfp8_kw_*): K split over a workgroup's waves and
  summed in LDS, vs the fp32 reference, with distinct per-row 1x32 / per-block 32x32
  scales, ragged M, odd tile counts, 1-4 K-waves and a NaN-filled output, and every
  tile the DSv4.1 table names at its own row's shape;
- ``_npl`` names launch without kernarg preload, bitwise equal to the name without;
- the public ops refuse an out that is not [M, N];
- mxpsh scale prefetch (``_sp``): bit-identical to the same kernel without it, on
  DeepSeek-V4.1 decode rows and deep-prefetch (PF >= 5) configs.


gfx950 also checks the OPUS MXFP8 1x32 backends: every kid of a8w8_mxfp8
(plain NT / NN / TT / TN) and of a8w8_mxfp8_bpreshuffle (NT, shuffled B)
(split-K kids at S = 2 / 4), the public route of a libtype "opus" tuned row
(injected, not read from the production CSVs), outputs and operands of 4 GiB
and more, K that is not a multiple of 256, overlapped last M / N tiles, any
positive M / N / K through the plain API, the
shapes the launchers must reject and the gemm_a8w8_mxfp8_opus API.

On gfx950 it also runs the 8-wave kernel with preshuffled
(aiter.ops.shuffle.shuffle_scale, flattened) x/w scales over the shapes given by
-mnk_preshuffled: the result must equal the row-major-scale result bit for bit,
rows of a partial 32-row scale group included. Over -mnk_public_preshuffled it
times the public gemm_a8w8_blockscale_bpreshuffle on the same scales
row-major and pre-shuffled (scales_preshuffled=True), at the shapes whose tuned
row is the 8-wave kernel (mxscale_bpreshuffle_8wave_kernel), bitwise equal.
"""

import argparse
import itertools
import tempfile
from unittest import mock

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.core import AITER_CONFIGS
from aiter.jit.utils.chip_info import get_cu_num
from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx
from aiter.ops import shuffle
from aiter.ops.gemm_op_a8w8 import _get_mxfp8_bpreshuffle_config
from aiter.ops.quant import per_group_quant_hip
from aiter.ops.shuffle import shuffle_mxfp8_bpreshuffle_scale, shuffle_weight
from aiter.test_common import benchmark, checkAllclose, perftest, run_perftest

# Shapes for a gfx950 without tuned rows: DeepSeek-V3 dense projections, ragged M included.
DEFAULT_MNK_GFX950 = [
    (m, n, k)
    for n, k in ((2112, 7168), (7168, 2048), (24576, 1536), (7168, 16384))
    for m in (1, 16, 37, 64, 300, 1024, 4096)
]
# MiniMax-M3.1 TP1 qkv, o_proj, shared gate_up / down, and M 1, 17, 37 in one M tile;
# M % 32 != 0 (and N=6160 for w_scale) leaves rows in a partial 32-row scale group.
PRESHUFFLED_MNK = [
    (m, n, k)
    for n, k in ((9856, 6144), (6144, 8192), (6144, 6144), (6144, 3072))
    for m in (1000, 3001, 8191, 8192, 16384)
] + [(1024, 6160, 3072), (1, 6144, 3072), (17, 7168, 2048), (37, 2112, 7168)]

# MiniMax-M3.1 TP1 GEMMs whose tuned rows are the 8-wave kernel: qkv, the dense
# MLP's gate / up and down, the shared expert's down; each with the 8-wave
# variant (waves_per_eu, xcd_swizzle) MiniMax-M3's table names for it today.
# The default run pins these rows in a table of its own, so a retune of the
# shipped table neither fails it nor drops a shape.
PUBLIC_PRESHUFFLED_ROWS = {
    (1024, 9856, 6144): (2, 8),
    (4096, 9856, 6144): (1, 4),
    (8192, 9856, 6144): (1, 4),
    (16384, 9856, 6144): (3, 4),
    (4096, 24576, 6144): (2, 4),
    (16384, 24576, 6144): (1, 4),
    (8192, 6144, 12288): (1, 4),
    (8192, 6144, 3072): (4, 4),
}
PUBLIC_PRESHUFFLED_MNK = list(PUBLIC_PRESHUFFLED_ROWS)


def pin_public_preshuffled_rows(directory):
    """Point the mxscale bpreshuffle lookup at a table holding only
    PUBLIC_PRESHUFFLED_ROWS, for this GPU."""
    import os

    from aiter.ops import gemm_op_a8w8
    from aiter.ops.flydsl.gemm_a8w8_mxfp8_8wave import make_mxfp8_8wave_kernel_name

    path = os.path.join(directory, "a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv")
    with open(path, "w") as f:
        f.write("gfx,cu_num,M,N,K,w_scale_block,libtype,kernelId,kernelName\n")
        for (m, n, k), variant in PUBLIC_PRESHUFFLED_ROWS.items():
            name = make_mxfp8_8wave_kernel_name(*variant)
            f.write(
                f"{get_gfx()},{get_cu_num()},{m},{n},{k},1x32,flydsl,mxfp8,{name}\n"
            )
    os.environ["AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE"] = path
    for cache in (
        AITER_CONFIGS.get_config_file,
        gemm_op_a8w8._load_mxscale_bpreshuffle_tuned,
        gemm_op_a8w8._mxscale_bpreshuffle_tuned_nk,
        gemm_op_a8w8.get_mxscale_bpreshuffle_config,
    ):
        cache.cache_clear()


# gfx950, untuned K that 128 does not divide: no mxpsh tile runs it, so the
# entry falls back to the batched GEMM's heuristic (DeepSeek-V4.1's
# shared-expert down projection at TP8).
RAGGED_K_MNK_GFX950 = [(6, 5120, 288), (2048, 5120, 288)]

# gfx950 K-wave decode GEMM: DSv4.1 decode wo_b, gate_up, wq_b; ragged M (250, 17) and
# K split 3 ways (2304). Tiles (block_m, block_n, K-waves, A-ring depth): odd 16-row
# (80, 112) / 16-column (80) tile counts, 1-4 K-waves, the 16-row tiles the dsv41 table
# runs at small M; a tile that does not fit a shape is skipped.
KWAVE_MNK_GFX950 = [
    (288, 5120, 8192),
    (250, 5120, 8192),
    (17, 5120, 8192),
    (288, 4608, 5120),
    (240, 5120, 2304),
    (64, 32768, 1280),
]
KWAVE_TILES_GFX950 = [
    (96, 64, 2, 3),
    (80, 80, 2, 3),
    (112, 64, 3, 2),
    (32, 128, 1, 3),
    (64, 64, 4, 3),
    (16, 16, 4, 3),
    (16, 32, 4, 3),
]
KWAVE_W_SCALE_BLOCKS = ["32x32", "1x32"]

# gfx950 mxpsh ``_sp`` (M, N, K, tile): DSv4.1 decode rows (dsv41 mxscale table), then
# deep prefetch (PF 7-8) with a partial last M tile. K tiles past the scale ring
# (SC_NB chunks of 4) wrap it at PF 3 (M=288/384, split-K included) and PF 7-8.
SP_CASES_GFX950 = [
    (192, 1792, 5120, "48x32x512_F8_F8_B16_w2_x4_sk1"),
    (192, 4608, 5120, "64x64x512_F8_F8_B16_w4_x4_sk1"),
    (288, 4608, 5120, "96x64x256_F8_F8_B16_w4_x4_sk1"),
    (384, 4608, 5120, "64x128x256_F8_F8_B16_w4_x1_sk1"),
    (192, 5120, 2304, "64x64x256_F8_F8_B16_w2_x4_sk1"),
    (288, 5120, 2304, "48x128x256_F8_F8_B16_w4_x2_sk1"),
    (288, 5120, 8192, "96x128x256_F8_F8_B16_w2_x4_sk2"),  # split-K + reduce
    (384, 5120, 8192, "64x128x256_F8_F8_B16_w4_x1_sk1"),
    (200, 1792, 5120, "32x64x128_F8_F8_B16_w2_x4_sk1"),
    (100, 1024, 8192, "32x32x256_F8_F8_B16_w2_x4_sk1"),
]


def run_torch(x, x_scale, weight, w_scale, w_block=(128, 128)):
    """fp32 reference from row-major 1x32 A-scales and w_block B-scales."""
    m, k = x.shape
    n = weight.shape[0]
    x_scale = torch.exp2(x_scale.view(torch.uint8).float() - 127)
    x = (x.float().view(m, k // 32, 32) * x_scale[..., None]).view(m, k)
    w_scale = torch.exp2(w_scale.view(torch.uint8).float() - 127)
    w_scale = w_scale.repeat_interleave(w_block[0], 0)[:n]
    w_scale = w_scale.repeat_interleave(w_block[1], 1)
    return x @ (weight.float() * w_scale).T


@perftest()
def run_gemm(x, weight, x_scale, w_scale, dtype=dtypes.bf16):
    return aiter.gemm_a8w8_mxfp8_bpreshuffle(x, weight, x_scale, w_scale, dtype)


@benchmark()
def test_gemm(m, n, k, dtype=dtypes.bf16):
    x = torch.randn(m, k, dtype=dtypes.bf16)
    weight = (torch.randn(n, k) * 0.02).to(dtypes.fp8)
    w_scale = torch.randint(122, 127, (n, k // 32), dtype=torch.uint8)
    w_scale = w_scale.view(dtypes.fp8_e8m0)
    xq, x_scale = per_group_quant_hip(
        x, quant_dtype=dtypes.fp8, group_size=32, scale_type=dtypes.fp8_e8m0
    )
    ref = run_torch(xq, x_scale, weight, w_scale, (1, 32))
    out, us = run_gemm(
        xq,
        shuffle_weight(weight, layout=(16, 16)),
        x_scale,
        shuffle_mxfp8_bpreshuffle_scale(w_scale),
        dtype,
    )
    err = checkAllclose(ref, out.float(), msg=f"M={m} N={n} K={k}: ")
    libtype, kernel_name, splitk, _ = _get_mxfp8_bpreshuffle_config(m, n, k)
    return {
        "libtype": libtype,
        "splitK": splitk,
        "us": round(us, 2),
        "TFLOPS": round(2 * m * n * k / us / 1e6, 1),
        "TB/s": round((m * k + n * k + m * n * 2) / us / 1e6, 2),
        "err": err,
        "kernelName": kernel_name,
    }


@benchmark()
def test_gemm_8wave_preshuffled_scales(m, n, k):
    from aiter.ops.flydsl.gemm_a8w8_mxfp8_8wave import flydsl_mxfp8_8wave_gemm

    x = torch.randn(m, k).to(dtypes.fp8)
    weight = (torch.randn(n, k) * 0.02).to(dtypes.fp8)
    # A scale per row and 32-K group: a row read with a wrong (or zero) scale shows.
    x_scale = torch.randint(124, 131, (m, k // 32), dtype=torch.uint8)
    w_scale = torch.randint(122, 127, (n, k // 32), dtype=torch.uint8)
    x_scale, w_scale = x_scale.view(dtypes.fp8_e8m0), w_scale.view(dtypes.fp8_e8m0)
    ref = run_torch(x, x_scale, weight, w_scale, (1, 32))
    weight = shuffle_weight(weight, layout=(16, 16))
    candidates = {
        "row": (x_scale, w_scale),
        "preshuffled": (
            shuffle.shuffle_scale(x_scale).view(-1),
            shuffle.shuffle_scale(w_scale).view(-1),
        ),
    }
    ret, outs = {}, {}
    for name, (xs, ws) in candidates.items():
        out = torch.full((m, n), float("nan"), dtype=dtypes.bf16)
        outs[name], us = run_perftest(flydsl_mxfp8_8wave_gemm, x, weight, xs, ws, out)
        err = checkAllclose(ref, outs[name].float(), msg=f"{name} M={m} N={n} K={k}: ")
        assert err == 0, f"{name} M={m} N={n} K={k}: {err:.2%} off the fp32 reference"
        ret[f"{name} us"] = round(us, 2)
        ret[f"{name} TFLOPS"] = round(2 * m * n * k / us / 1e6, 1)
        ret[f"{name} TB/s"] = round((m * k + n * k + m * n * 2) / us / 1e6, 2)
        ret[f"{name} err"] = err
    assert torch.equal(
        outs["preshuffled"], outs["row"]
    ), f"M={m} N={n} K={k}: preshuffled scales differ from row-major scales"
    return ret


@benchmark()
def test_public_gemm_preshuffled_scales(m, n, k):
    from aiter.ops.gemm_op_a8w8 import (
        gemm_a8w8_blockscale_bpreshuffle,
        mxscale_bpreshuffle_8wave_kernel,
    )

    kernel = mxscale_bpreshuffle_8wave_kernel(m, n, k)
    if kernel is None:
        return {"kernelName": None}  # no 8-wave row: nothing reads the layout
    x = torch.randn(m, k).to(dtypes.fp8)
    weight = shuffle_weight((torch.randn(n, k) * 0.02).to(dtypes.fp8), layout=(16, 16))
    x_scale = torch.randint(124, 131, (m, k // 32), dtype=torch.uint8)
    w_scale = torch.randint(122, 127, (n, k // 32), dtype=torch.uint8)
    x_scale, w_scale = x_scale.view(dtypes.fp8_e8m0), w_scale.view(dtypes.fp8_e8m0)
    pre = (
        shuffle.shuffle_scale(x_scale).view(-1),
        shuffle.shuffle_scale(w_scale).view(-1),
    )
    row, row_us = run_perftest(
        gemm_a8w8_blockscale_bpreshuffle, x, weight, x_scale, w_scale
    )
    out, pre_us = run_perftest(
        gemm_a8w8_blockscale_bpreshuffle,
        x,
        weight,
        *pre,
        scales_preshuffled=True,
    )
    assert torch.equal(
        out, row
    ), f"M={m} N={n} K={k}: pre-shuffled scales differ from row-major scales"
    return {
        "row us": round(row_us, 2),
        "preshuffled us": round(pre_us, 2),
        "change %": round(100 * (pre_us - row_us) / row_us, 1),
        "kernelName": kernel,
    }


def test_w_scale_layout(n=64, kb=16):
    """[N, K/32] e8m0: gfx1250 family at n32k4 offsets, gfx950 unchanged; bad shapes raise."""
    w_scale = torch.randint(0, 255, (n, kb), dtype=torch.uint8, device="cpu")
    r = torch.arange(n, device="cpu")[:, None]
    c = torch.arange(kb, device="cpu")[None, :]
    n32k4 = (r // 32 * (kb // 4) + c // 4) * 128 + r % 32 * 4 + c % 4
    for gfx, offset in (
        ("gfx1250", n32k4),
        ("gfx1250-strict", n32k4),
        ("gfx950", None),
    ):
        with mock.patch.object(shuffle, "get_gfx_runtime", return_value=gfx):
            out = shuffle_mxfp8_bpreshuffle_scale(w_scale.view(dtypes.fp8_e8m0))
            for bad in ((48, 16), (64, 6)) if offset is not None else ():
                try:
                    shuffle_mxfp8_bpreshuffle_scale(torch.zeros(bad, device="cpu"))
                    raise AssertionError(f"{gfx}: [N, K/32]={bad} must be refused")
                except ValueError:
                    pass
        assert out.shape == w_scale.shape and out.dtype == dtypes.fp8_e8m0, gfx
        flat = out.view(torch.uint8).flatten()
        got = flat.view(n, kb) if offset is None else flat[offset]
        assert torch.equal(got, w_scale), f"{gfx}: wrong w_scale layout"
    aiter.logger.info("shuffle_mxfp8_bpreshuffle_scale layout: OK")


# ---- OPUS a8w8_mxfp8 / a8w8_mxfp8_bpreshuffle (gfx950) ------------------------
# Ragged M / N tails, an N below every tile width, and a tile-aligned shape (the
# only one the "nob" kid runs); M % 16 and N % 16 so every layout is legal.
# K % 256 != 0 (the "np" / persistent kids): a partial last K tile (288), an odd
# number of whole ones (1152) and less than one (96).
DEFAULT_OPUS_MNK = [
    (304, 400, 768),
    (1008, 4128, 2048),
    (16, 128, 256),
    (2048, 1536, 7168),
    (304, 400, 288),
    (1008, 528, 1152),
    (48, 272, 96),
    # M / N that 16 does not divide: the plain "np" kids' overlapped last tile,
    # and a partial tile (below every tile width) with an odd K tile count.
    (1023, 1029, 768),
    (263, 1001, 288),
    (100, 121, 384),
]
# A 4 GiB C: a 32-bit buffer range over all of C wraps here, so these need the
# kernel's per-tile 64-bit C base (and fault or drop rows without it).
DEFAULT_OPUS_LARGE_MNK = [(32768, 65536, 256)]
# A / B over 4 GiB: 32-bit offsets from the start of the operand wrap here, so
# these need the kernel's 64-bit base per tile (row-major operand) or per K tile
# (stored [K, M] / [K, N]). Tile-aligned (the "nob" kid runs them too) and with
# an M / N that 16 does not divide (the "np" kid's overlapped last tile).
DEFAULT_OPUS_LARGE_AB_MNK = [
    (1050624, 256, 4096),
    (256, 1050624, 4096),
    (1050625, 257, 4096),
    (257, 1050625, 4096),
]
OPUS_LAYOUTS = ["NT", "NN", "TT", "TN"]
PLAIN, BPRESHUFFLE = "a8w8_mxfp8", "a8w8_mxfp8_bpreshuffle"


def opus_registry(family=PLAIN):
    from csrc.opus_gemm.opus_gemm_common import get_registry

    return get_registry(family, get_gfx(), get_cu_num())


def opus_inputs(m, n, k, layout, family=PLAIN):
    """Quantized operands as the layout stores them: A [M, K] or the [M, K] view
    of A stored [K, M]; B [N, K] or the [N, K] view of B stored [K, N]
    (a8w8_mxfp8_bpreshuffle: NT, B the shuffle_weight of [N, K])."""

    def quant(rows):
        # Row blocks: a multi-GiB operand's bf16 source does not have to fit.
        parts = [
            per_group_quant_hip(
                torch.randn(min(8192, rows - r), k, dtype=dtypes.bf16),
                quant_dtype=dtypes.fp8,
                group_size=32,
                scale_type=dtypes.fp8_e8m0,
            )
            for r in range(0, rows, 8192)
        ]
        return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])

    xq, x_scale = quant(m)
    wq, w_scale = quant(n)
    a = xq if layout[0] == "N" else xq.T.contiguous().T
    if family == BPRESHUFFLE:
        b = shuffle_weight(wq, layout=(16, 16))
    else:
        b = wq if layout[1] == "T" else wq.T.contiguous().T
    return xq, x_scale, wq, w_scale, a, b


def run_opus(a, b, y, x_scale, w_scale, kid, split_k, family=PLAIN):
    from aiter.ops.opus import opus_gemm

    return opus_gemm(
        a,
        b,
        y,
        kid=kid,
        family=family,
        layout="bpreshuffle" if family == BPRESHUFFLE else "plain",
        x_scale=x_scale,
        w_scale=w_scale,
        split_k=split_k,
    )


def opus_err(xq, x_scale, wq, w_scale, y):
    """Mismatch fraction against the fp32 reference, row block by row block
    (a 4 GiB output's reference does not fit at once); the worst block counts."""
    m, n = y.shape
    rows = max(1, (1 << 27) // n)
    return max(
        checkAllclose(
            run_torch(xq[r : r + rows], x_scale[r : r + rows], wq, w_scale, (1, 32)),
            y[r : r + rows].float(),
            printLog=False,
        )
        for r in range(0, m, rows)
    )


@benchmark()
def test_opus(m, n, k, family, layout, kid, split_k):
    xq, x_scale, wq, w_scale, a, b = opus_inputs(m, n, k, layout, family)
    # NaN sentinel: an element the kernel leaves unwritten fails the comparison.
    y = torch.full((m, n), float("nan"), dtype=dtypes.bf16)
    run_opus(a, b, y, x_scale, w_scale, kid, split_k, family)
    err = opus_err(xq, x_scale, wq, w_scale, y)
    # No rotated input copies for a multi-GiB output (each would be a full C).
    rotate = 1 if 2 * m * n >= 1 << 31 else 0
    _, us = run_perftest(
        run_opus,
        a,
        b,
        y,
        x_scale,
        w_scale,
        kid,
        split_k,
        family,
        num_rotate_args=rotate,
    )
    assert (
        err == 0
    ), f"OPUS {family} kid {kid} {layout} M={m} N={n} K={k} S={split_k}: err {err}"
    return {
        "gfx": get_gfx(),
        "kernel": opus_registry(family)[kid].name,
        "us": round(us, 2),
        "TFLOPS": round(2 * m * n * k / us / 1e6, 1),
        "TB/s": round((m * k + n * k + m * n * 2) / us / 1e6, 2),
        "err": err,
    }


@benchmark()
def test_opus_large_operand(m, n, k, family, layout, kid):
    """An A or B over 4 GiB. The reference covers the rows (columns) where an
    addressing error shows: both ends of the operand and the rows on either
    side of each 2 GiB multiple of its byte offset."""
    xq, x_scale, wq, w_scale, a, b = opus_inputs(m, n, k, layout, family)
    y = torch.full((m, n), float("nan"), dtype=dtypes.bf16)
    run_opus(a, b, y, x_scale, w_scale, kid, 0, family)
    torch.cuda.synchronize()
    assert not bool(y.isnan().any()), f"{family} kid {kid} {layout}: unwritten C"

    def sample(rows):
        edges = [0, rows] + [(g << 31) // k for g in range(1, rows * k >> 31)]
        picked = torch.cat(
            [torch.arange(max(0, e - 256), min(rows, e + 256)) for e in edges]
        )
        return picked.unique()

    rows, cols = sample(m), sample(n)
    err = checkAllclose(
        run_torch(xq[rows], x_scale[rows], wq[cols], w_scale[cols], (1, 32)),
        y[rows][:, cols].float(),
        printLog=False,
    )
    assert err == 0, f"OPUS {family} kid {kid} {layout} M={m} N={n} K={k}: err {err}"
    return {
        "kernel": opus_registry(family)[kid].name,
        "layout": layout,
        "A GiB": round(m * k / 2**30, 2),
        "B GiB": round(n * k / 2**30, 2),
        "err": err,
    }


@benchmark()
def test_opus_route(m, n, k, kid, split_k):
    """gemm_a8w8_mxfp8_bpreshuffle on an injected libtype "opus" row runs that
    a8w8_mxfp8_bpreshuffle kid."""
    import aiter.ops.opus as opus_pkg
    from aiter.ops import gemm_op_a8w8

    name = opus_registry(BPRESHUFFLE)[kid].name
    xq, x_scale, wq, w_scale, _, b = opus_inputs(m, n, k, "NT", BPRESHUFFLE)
    real_config, real_opus_gemm = (
        gemm_op_a8w8._get_mxfp8_bpreshuffle_config,
        opus_pkg.opus_gemm,
    )
    launched = []

    def spy(*args, **kwargs):
        launched.append((kwargs["kid"], kwargs["split_k"]))
        return real_opus_gemm(*args, **kwargs)

    gemm_op_a8w8._get_mxfp8_bpreshuffle_config = lambda M, N, K, *_: (
        "opus",
        name,
        split_k,
        gemm_op_a8w8._opus_mxfp8_kid(M, N, K, name, split_k),
    )
    opus_pkg.opus_gemm = spy
    try:
        out, us = run_gemm(xq, b, x_scale, w_scale)
    finally:
        gemm_op_a8w8._get_mxfp8_bpreshuffle_config = real_config
        opus_pkg.opus_gemm = real_opus_gemm
    assert launched and set(launched) == {(kid, split_k)}, launched
    err = opus_err(xq, x_scale, wq, w_scale, out)
    assert err == 0, f"public route to {name}: err {err}"
    return {"kernel": name, "us": round(us, 2), "err": err}


def check_opus_route_fallbacks():
    """A libtype "opus" row beyond its own dense shape: a ragged M under a
    padded-M row (the row's own kid runs it), a strided out and a strided XQ."""
    import aiter.ops.opus as opus_pkg
    from aiter.ops import gemm_op_a8w8

    kids = opus_registry(BPRESHUFFLE)
    np_kid, inst = next((k, i) for k, i in kids.items() if i.co_variant == "np")
    n, k = 3 * inst.B_N, 768
    real_config, real_opus_gemm = (
        gemm_op_a8w8._get_mxfp8_bpreshuffle_config,
        opus_pkg.opus_gemm,
    )
    launched = []

    def spy(*args, **kwargs):
        launched.append(kwargs["kid"])
        return real_opus_gemm(*args, **kwargs)

    rows = []
    gemm_op_a8w8._get_mxfp8_bpreshuffle_config = lambda M, N, K, *_: (
        "opus",
        inst.name,
        1,
        gemm_op_a8w8._opus_mxfp8_kid(M, N, K, inst.name, 1),
    )
    opus_pkg.opus_gemm = spy
    try:
        for case, m, want in (
            ("ragged M under a padded-M row", 2 * inst.B_M + 1, np_kid),
            ("strided out", 2 * inst.B_M, np_kid),
            ("strided XQ", 2 * inst.B_M, np_kid),
        ):
            xq, x_scale, wq, w_scale, _, b = opus_inputs(m, n, k, "NT", BPRESHUFFLE)
            a = xq
            if case == "strided XQ":
                a = torch.empty(m, k + 64, dtype=xq.dtype)[:, :k]
                a.copy_(xq)
            # NaN sentinel: the gap of a strided out must stay untouched.
            base = torch.full((m, n + 16), float("nan"), dtype=dtypes.bf16)
            out = base[:, :n] if case == "strided out" else base[:, :n].contiguous()
            del launched[:]
            got = aiter.gemm_a8w8_mxfp8_bpreshuffle(a, b, x_scale, w_scale, out=out)
            err = opus_err(xq, x_scale, wq, w_scale, out)
            assert got is out and launched == [want], (case, launched, want)
            assert err == 0, f"{case}: err {err}"
            assert bool(base[:, n:].isnan().all()), f"{case}: wrote outside out"
            rows.append({"case": case, "M": m, "kid": launched[0], "err": err})
    finally:
        gemm_op_a8w8._get_mxfp8_bpreshuffle_config = real_config
        opus_pkg.opus_gemm = real_opus_gemm
    return rows


def check_opus_rejects():
    """Inputs the launchers must refuse (a wrong result here is silent)."""
    kids = opus_registry()
    sk = next(kid for kid, inst in kids.items() if inst.co_variant == "sk")
    nob = next(kid for kid, inst in kids.items() if inst.co_variant == "nob")
    np_kid = next(kid for kid, inst in kids.items() if inst.co_variant == "np")
    xq, x_scale, _, w_scale, _, b = opus_inputs(304, 416, 768, "NT")
    padded = torch.empty(304, 768 + 64, dtype=xq.dtype)[:, :768]
    padded.copy_(xq)
    # The "np" kids store C 16 bytes at a time: N >= 8 (the API pads below).
    _, x_scale_t, _, w_scale_t, a_t, b_t = opus_inputs(120, 4, 768, "TT")
    # The bpreshuffle family has the NT image only.
    _, _, _, _, a_nn, b_nn = opus_inputs(304, 416, 768, "NN")
    cases = {
        "non-dense XQ strides": (padded, b, x_scale, w_scale, PLAIN, np_kid, 0),
        "N below 8": (
            a_t,
            b_t,
            x_scale_t,
            w_scale_t,
            PLAIN,
            np_kid,
            0,
        ),
        "nob kid on a ragged M": (xq, b, x_scale, w_scale, PLAIN, nob, 0),
        "split_k on a non-split-K kid": (xq, b, x_scale, w_scale, PLAIN, np_kid, 2),
        "K not a multiple of split_k * 256": (xq, b, x_scale, w_scale, PLAIN, sk, 8),
        "bpreshuffle with B stored [K, N]": (
            a_nn,
            b_nn,
            x_scale,
            w_scale,
            BPRESHUFFLE,
            np_kid,
            0,
        ),
    }
    rows = []
    for case, (a, bb, xs, ws, family, kid, split_k) in cases.items():
        y = torch.empty(a.shape[0], bb.shape[0], dtype=dtypes.bf16)
        try:
            run_opus(a, bb, y, xs, ws, kid, split_k, family)
            torch.cuda.synchronize()
            rejected = False
        except (RuntimeError, ValueError):
            rejected = True
        assert rejected, f"OPUS accepted: {case}"
        rows.append({"case": case, "kid": kid, "rejected": rejected})
    # A split-K workspace past 4 GiB: the planner must not choose it.
    from aiter.ops.opus.gemm_op_a8w8 import a8w8_mxfp8_kid_runs

    over = not a8w8_mxfp8_kid_runs(kids[sk], 8192, 65536, 1536, 2)
    assert over, "split-K workspace over 4 GiB accepted"
    rows.append({"case": "split-K workspace > 4 GiB", "kid": sk, "rejected": over})
    # The scales of a ragged K are launched ceil(K / 256) * 8 wide: M * that
    # stride is what the kernel's 32-bit row offset must hold.
    pitch = not a8w8_mxfp8_kid_runs(kids[np_kid], 1 << 28, 16, 32)
    assert pitch, "scale row offset past 2^31 accepted"
    rows.append({"case": "M=2^28 on K=32 scales", "kid": np_kid, "rejected": pitch})
    # A K past int32 would be truncated by the launcher.
    big_k = not a8w8_mxfp8_kid_runs(kids[np_kid], 16, 16, (1 << 32) + 256, 0, "TN")
    assert big_k, "K past int32 accepted"
    rows.append({"case": "K=2^32+256 (TN)", "kid": np_kid, "rejected": big_k})
    # A K that is not a multiple of 256 is rounded up to a K tile pair in int32.
    persistent = next(kid for kid, inst in kids.items() if inst.co_variant == "")
    for kid in (np_kid, persistent):
        top_k = (1 << 31) - 128
        runs = a8w8_mxfp8_kid_runs(kids[kid], 16, 16, top_k - 256, 0, "TN")
        assert runs, f"kid {kid}: K=2^31-384 (TN) not accepted"
        ragged = not a8w8_mxfp8_kid_runs(kids[kid], 16, 16, top_k, 0, "TN")
        assert ragged, f"kid {kid}: K=2^31-128 accepted (K + 255 overflows int32)"
        rows.append({"case": "K=2^31-128 (TN)", "kid": kid, "rejected": ragged})
    # splitk_reduce_kernel runs one row per grid.y block.
    tall_m = 65536
    tall = not a8w8_mxfp8_kid_runs(kids[sk], tall_m, 256, 512, 2)
    try:
        run_opus(
            torch.empty(tall_m, 512, dtype=xq.dtype),
            torch.empty(256, 512, dtype=xq.dtype),
            torch.empty(tall_m, 256, dtype=dtypes.bf16),
            torch.empty(tall_m, 16, dtype=x_scale.dtype),
            torch.empty(256, 16, dtype=w_scale.dtype),
            sk,
            2,
        )
        torch.cuda.synchronize()
        tall = False
    except (RuntimeError, ValueError):
        pass
    assert tall, f"split-K reduce on M={tall_m} accepted"
    rows.append({"case": f"split-K on M={tall_m}", "kid": sk, "rejected": tall})
    # A short M on a very wide N: the stores of the tile rows past M would wrap
    # back into C, so planner and launcher bound a whole tile of rows.
    inst = kids[np_kid]
    wide_n = -(-(1 << 30) // (inst.B_M - 1) // 16) * 16
    wide = not a8w8_mxfp8_kid_runs(inst, 16, wide_n, 256)
    try:
        run_opus(
            torch.empty(16, 256, dtype=xq.dtype),
            torch.empty(wide_n, 256, dtype=xq.dtype),
            torch.empty(16, wide_n, dtype=dtypes.bf16),
            torch.empty(16, 8, dtype=x_scale.dtype),
            torch.empty(wide_n, 8, dtype=w_scale.dtype),
            np_kid,
            0,
        )
        torch.cuda.synchronize()
        wide = False
    except (RuntimeError, ValueError):
        pass
    assert wide, f"short M on N={wide_n} accepted (tile rows past M wrap into C)"
    rows.append({"case": f"M=16 on N={wide_n}", "kid": np_kid, "rejected": wide})
    return rows


@benchmark()
def test_opus_api(m, n, k, layout):
    """gemm_a8w8_mxfp8_opus on plain NT / NN / TT / TN storage, kid picked by shape."""
    from aiter.ops.opus import gemm_a8w8_mxfp8_opus
    from aiter.ops.opus.gemm_op_a8w8 import _select_a8w8_mxfp8_kid

    xq, x_scale, wq, w_scale, a, b = opus_inputs(m, n, k, layout)
    y, us = run_perftest(gemm_a8w8_mxfp8_opus, a, b, x_scale, w_scale)
    err = opus_err(xq, x_scale, wq, w_scale, y)
    assert err == 0, f"API {layout} M={m} N={n} K={k}: err {err}"
    kid = _select_a8w8_mxfp8_kid(layout, m, n, k, get_gfx(), get_cu_num())
    return {"kernel": opus_registry()[kid].name, "us": round(us, 2), "err": err}


def check_opus_api():
    """gemm_a8w8_mxfp8_opus: explicit kernelId + out, unsupported storage and
    shapes rejected."""
    from aiter.ops.opus import gemm_a8w8_mxfp8_opus

    kids = opus_registry()
    sk = next(kid for kid, inst in kids.items() if inst.co_variant == "sk")
    rows = []
    # A split-K kid by kernelId (it picks its split) into the caller's buffer.
    xq, x_scale, wq, w_scale, a, b = opus_inputs(304, 416, 1024, "TN")
    out = torch.full((304, 416), float("nan"), dtype=dtypes.bf16)
    y = gemm_a8w8_mxfp8_opus(a, b, x_scale, w_scale, kernelId=sk, out=out)
    err = opus_err(xq, x_scale, wq, w_scale, y)
    assert (
        y.data_ptr() == out.data_ptr() and err == 0
    ), f"kernelId {sk} + out: err {err}"
    rows.append({"case": "kernelId (split-K) + out", "kid": sk, "ok": True})
    # K % 32 != 0: ceil(K / 32) scale groups, the last one over K % 32 elements,
    # read in place (the kernel rewrites the row-major chunks at K).
    m, n, k = 304, 416, 1025
    groups = -(-k // 32)

    def ragged_k(rows):
        x = torch.zeros(rows, groups * 32, dtype=dtypes.bf16)
        x[:, :k] = torch.randn(rows, k, dtype=dtypes.bf16)
        return per_group_quant_hip(
            x, quant_dtype=dtypes.fp8, group_size=32, scale_type=dtypes.fp8_e8m0
        )

    (xq_k, x_scale_k), (wq_k, w_scale_k) = ragged_k(m), ragged_k(n)
    ref = run_torch(xq_k, x_scale_k, wq_k, w_scale_k, (1, 32))
    for layout in OPUS_LAYOUTS:
        a_k, b_k = xq_k[:, :k].contiguous(), wq_k[:, :k].contiguous()
        y = gemm_a8w8_mxfp8_opus(
            a_k if layout[0] == "N" else a_k.T.contiguous().T,
            b_k if layout[1] == "T" else b_k.T.contiguous().T,
            x_scale_k,
            w_scale_k,
        )
        err = checkAllclose(ref, y.float(), printLog=False)
        assert err == 0, f"API {layout} K={k}: err {err}"
        rows.append({"case": f"K={k} {layout}", "kid": None, "ok": True})
    # Any M / N / K on every plain layout: overlapped last tiles (M, N of a
    # tile or more), a matrix below a tile, an N below 8 (padded by the API),
    # a K that is a multiple of 32, of 16 or of neither, and one below 16; one
    # case into ``out``.
    for m, n, k in (
        (17, 17, 17),
        (24, 40, 40),
        (312, 416, 768),
        (1023, 1023, 1023),
        (300, 1000, 288),
        (257, 130, 1040),
        (1029, 77, 48),
        (100, 5, 384),
        (9, 121, 128),
        # One row: the same memory stored [1, K] or [K, 1], run row-major.
        (1, 40, 129),
        (40, 1, 257),
        (1, 1, 1025),
    ):
        groups = -(-k // 32)

        def one(rows, k=k, groups=groups):
            x = torch.zeros(rows, groups * 32, dtype=dtypes.bf16)
            x[:, :k] = torch.randn(rows, k, dtype=dtypes.bf16)
            return per_group_quant_hip(
                x, quant_dtype=dtypes.fp8, group_size=32, scale_type=dtypes.fp8_e8m0
            )

        (xq_t, xs_t), (wq_t, ws_t) = one(m), one(n)
        ref = run_torch(xq_t, xs_t, wq_t, ws_t, (1, 32))
        for layout in OPUS_LAYOUTS:
            a_t = xq_t[:, :k].contiguous()
            b_t = wq_t[:, :k].contiguous()
            out = torch.full((m, n), float("nan"), dtype=dtypes.bf16)
            y = gemm_a8w8_mxfp8_opus(
                a_t if layout[0] == "N" else a_t.T.contiguous().T,
                b_t if layout[1] == "T" else b_t.T.contiguous().T,
                xs_t,
                ws_t,
                out=out if n == 77 else None,
            )
            err = checkAllclose(ref, y.float(), printLog=False)
            assert err == 0, f"API {layout} M={m} N={n} K={k}: err {err}"
            assert n != 77 or y.data_ptr() == out.data_ptr()
            rows.append(
                {"case": f"M={m} N={n} K={k} {layout}", "kid": None, "ok": True}
            )
    # K % 32 != 0 on every "np" kid: an even and an odd number of K tiles (the
    # odd one runs its zero-scale tile first).
    np_kids = [kid for kid, inst in kids.items() if inst.co_variant == "np"]
    for m, n, k in ((300, 419, 1000), (300, 419, 289)):
        groups = -(-k // 32)

        def one_k(rows, k=k, groups=groups):
            x = torch.zeros(rows, groups * 32, dtype=dtypes.bf16)
            x[:, :k] = torch.randn(rows, k, dtype=dtypes.bf16)
            return per_group_quant_hip(
                x, quant_dtype=dtypes.fp8, group_size=32, scale_type=dtypes.fp8_e8m0
            )

        (xq_r, xs_r), (wq_r, ws_r) = one_k(m), one_k(n)
        ref = run_torch(xq_r, xs_r, wq_r, ws_r, (1, 32))
        a_r, b_r = xq_r[:, :k].contiguous(), wq_r[:, :k].contiguous()
        for kid, layout in itertools.product(np_kids, OPUS_LAYOUTS):
            args = (
                a_r if layout[0] == "N" else a_r.T.contiguous().T,
                b_r if layout[1] == "T" else b_r.T.contiguous().T,
                xs_r,
                ws_r,
            )
            y = gemm_a8w8_mxfp8_opus(*args, kernelId=kid)
            err = checkAllclose(ref, y.float(), printLog=False)
            assert err == 0, f"kid {kid} {layout} M={m} N={n} K={k}: err {err}"
        rows.append({"case": f"K={k} on every np kid", "kid": None, "ok": True})
    padded = torch.empty(416, 1024 + 64, dtype=wq.dtype)[:, :1024]
    padded.copy_(wq)
    cases = {
        "non-dense WQ": (xq, padded, x_scale, w_scale, "needs dense"),
        # ceil(1025 / 32) = 33 scale groups, not K // 32 = 32.
        "K=1025 with K // 32 scale groups": (
            xq_k[:, :k].contiguous(),
            wq_k[:, :k].contiguous(),
            x_scale_k[:, : k // 32].contiguous(),
            w_scale_k,
            "x_scale / w_scale must be",
        ),
    }
    for case, (aa, bb, xs, ws, match) in cases.items():
        try:
            gemm_a8w8_mxfp8_opus(aa, bb, xs, ws)
            rejected = False
        except ValueError as e:
            rejected = match in str(e)
        assert rejected, f"API accepted: {case}"
        rows.append({"case": case, "kid": None, "ok": rejected})
    return rows


def opus_cases(mnks, family, layouts):
    """(m, n, k, family, layout, kid, split_k) for every kid of ``family`` that
    runs the shape."""
    from aiter.ops.opus.gemm_op_a8w8 import a8w8_mxfp8_kid_runs

    for (m, n, k), layout, (kid, inst) in itertools.product(
        mnks, layouts, sorted(opus_registry(family).items())
    ):
        for split_k in (2, 4) if inst.co_variant == "sk" else (0,):
            if a8w8_mxfp8_kid_runs(inst, m, n, k, split_k, layout):
                yield m, n, k, family, layout, kid, split_k


@benchmark()
def test_gemm_gfx950(m, n, k, kernel, w_scale_block):
    """gfx950: one backend kernelName injected into the dispatcher (no tuned table),
    against the fp32 reference, with e8m0 scales distinct per row / 32-K block (a scale
    on the wrong row or block moves the result by a power of two) and a NaN-filled
    output (an element never stored fails). Beside it a baseline:
    - K-wave (flydsl_mxfp8_kw_*): the mxpsh heuristic tile; a 1x32 w_scale repeating a
      32x32 one must also give the 32x32 bits;
    - mxpsh ``_pf_sp``: the same kernel without ``_sp``, whose bits ``_sp`` must match
      (same MFMAs, same K order) over repeated runs, where a scale read racing its
      DMA would show as a flaky mismatch."""
    from aiter.ops.flydsl.gemm_a8w8_mxfp8_kwave import parse_mxfp8_kwave_kernel_name
    from aiter.ops.flydsl.gemm_tune.flydsl_gemm_mxscale_preshuffle_common import (
        parse_kernel_name,
    )
    from aiter.ops.flydsl.mxscale_preshuffle_kernels import run_gemm_a8w8_mxfp8_gfx950

    sp = kernel.endswith("_sp")
    baseline = kernel[: -len("_sp")] if sp else None
    if sp:
        assert parse_kernel_name(kernel)["scale_prefetch"], kernel
        assert not parse_kernel_name(baseline)["scale_prefetch"], baseline
    else:
        assert parse_mxfp8_kwave_kernel_name(kernel) is not None, kernel

    g = torch.Generator(device="cuda").manual_seed(0)
    x = (torch.randn(m, k, generator=g) * 2).to(dtypes.fp8)
    w = (torch.randn(n, k, generator=g) * 2).to(dtypes.fp8)
    xs, ws32, ws1 = (
        torch.randint(122, 133, shape, dtype=torch.uint8, generator=g).view(
            dtypes.fp8_e8m0
        )
        for shape in ((m, k // 32), (n // 32, k // 32), (n, k // 32))
    )
    wsh = shuffle_weight(w, layout=(16, 16))
    ws, w_block = (ws32, (32, 32)) if w_scale_block == "32x32" else (ws1, (1, 32))
    # per element: the bf16 rounding of the output (2^-8 relative) plus 5e-5 of
    # sum |x w|, the scale of the fp32 summation-order and fp8-product error
    ref = run_torch(x, xs, w, ws, w_block)
    absref = run_torch(x.float().abs(), xs, w.float().abs(), ws, w_block)
    nan_out = torch.full((m, n), float("nan"), dtype=dtypes.bf16)

    flops = 2 * m * n * k
    nbytes = m * k + n * k + m * n * 2
    ret = {"gfx": get_gfx()}
    outs = {}
    from aiter.ops.flydsl import gemm_a8w8_mxfp8_kwave as kwave_mod

    for cname, kname in {"kernel": kernel, "baseline": baseline}.items():
        out = outs[cname] = nan_out.clone()
        # the dispatcher falls back to the mxpsh heuristic when a K-wave row does not
        # run the shape: the K-wave entry must actually have run (and only for it)
        with mock.patch.object(
            kwave_mod,
            "run_gemm_a8w8_mxfp8_kwave",
            wraps=kwave_mod.run_gemm_a8w8_mxfp8_kwave,
        ) as kwave_spy:
            _, us = run_perftest(
                run_gemm_a8w8_mxfp8_gfx950,
                x, wsh, xs, ws, out, kname, w_scale_block,
                num_iters=20, num_warmup=3,
            )  # fmt: skip
        ran_kwave = kwave_spy.call_count > 0
        assert ran_kwave == (cname == "kernel" and not sp), (kname, ran_kwave)
        assert not torch.isnan(out).any(), f"{kname}: unwritten output elements"
        err = checkAllclose(
            ref / absref, out.float() / absref, rtol=2**-8, atol=5e-5, msg=f"{kname}: "
        )
        assert err == 0, f"{kname}: {err:.2%} of elements outside rtol/atol"
        ret[f"{cname} us"] = us
        ret[f"{cname} TFLOPS"] = flops / us / 1e6
        ret[f"{cname} TB/s"] = nbytes / us / 1e6
        ret[f"{cname} err"] = err

    same = []
    if sp:
        for _ in range(5):
            got = nan_out.clone()
            run_gemm_a8w8_mxfp8_gfx950(x, wsh, xs, ws, got, kernel, w_scale_block)
            same.append((got, outs["baseline"]))
    elif w_scale_block == "1x32":
        # the 1x32 form of the 32x32 scale goes through the shuffled-scale path: same sums
        ws32_as_1x32 = ws32.view(torch.uint8).repeat_interleave(32, 0)
        out1, out32 = nan_out.clone(), nan_out.clone()
        run_gemm_a8w8_mxfp8_gfx950(
            x, wsh, xs, ws32_as_1x32.view(dtypes.fp8_e8m0), out1, kernel, "1x32"
        )
        run_gemm_a8w8_mxfp8_gfx950(x, wsh, xs, ws32, out32, kernel, "32x32")
        same.append((out1, out32))
    for a, b in same:
        assert torch.equal(a.view(torch.int16), b.view(torch.int16)), kernel
    return ret


def test_bad_out_raises(m=17, n=5120, k=8192):
    """The public ops refuse an ``out`` that is not ``[M, N]`` on A's device before any
    backend runs: every backend writes through a raw address, so a (1, N) out would
    take stores past its end. A non-contiguous out of the right shape still runs the
    K-wave kernel, bitwise equal to a contiguous one."""
    from aiter.ops.flydsl.mxscale_preshuffle_kernels import run_gemm_a8w8_mxfp8_gfx950
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale_bpreshuffle

    x = (torch.randn(m, k) * 2).to(dtypes.fp8)
    w = shuffle_weight((torch.randn(n, k) * 0.02).to(dtypes.fp8), layout=(16, 16))
    xs = torch.randint(124, 131, (m, k // 32), dtype=torch.uint8).view(dtypes.fp8_e8m0)
    ws1, ws32 = (
        torch.randint(122, 127, shape, dtype=torch.uint8).view(dtypes.fp8_e8m0)
        for shape in ((n, k // 32), (n // 32, k // 32))
    )
    for op, ws in (
        (aiter.gemm_a8w8_mxfp8_bpreshuffle, ws1),
        (gemm_a8w8_blockscale_bpreshuffle, ws32),
    ):
        try:
            op(x, w, xs, ws, out=torch.empty(1, n, dtype=dtypes.bf16))
        except ValueError:
            continue
        raise AssertionError(f"{op.__name__} ran into a (1, {n}) out")
    name = "flydsl_mxfp8_kw_64x64_kw4_d3_F8_F8_B16"
    out = torch.empty(m, n, dtype=dtypes.bf16)
    run_gemm_a8w8_mxfp8_gfx950(x, w, xs, ws32, out, name, "32x32")
    strided = torch.full((n, m), float("nan"), dtype=dtypes.bf16).T  # (M, N) view
    run_gemm_a8w8_mxfp8_gfx950(x, w, xs, ws32, strided, name, "32x32")
    assert torch.equal(strided, out), "non-contiguous out differs from contiguous out"
    aiter.logger.info("public ops: (1, N) out rejected; K-wave strided out OK")


# ``_npl`` rows (kimik3, minimax_m3) and the kernel each names, at its row's shape
NPL_CASES_GFX950 = [
    ("mxpsh", 2, 3072, 512, "flydsl_mxpsh_16x16x256_F8_F8_B16_w4_x0_sk1_pf_nt"),
    (
        "bmm",
        1024,
        3072,
        6144,
        "flydsl_bmm_mxfp8_mfma_t64x192x128_w1x4_nb4_sk1_bd2_xcd4",
    ),
]


def test_npl_runs_without_preload():
    """A ``_npl`` kernelName launches its kernel without kernarg preload (the launcher
    factory gets kernarg_preload=False; the name without ``_npl`` gets True), and the
    output is bitwise the one with preload."""
    from aiter.ops.flydsl import batched_gemm_a8w8_gfx950 as bmm
    from aiter.ops.flydsl import mxscale_preshuffle_kernels as mxpsh

    for kind, m, n, k, name in NPL_CASES_GFX950:
        x = (torch.randn(m, k) * 2).to(dtypes.fp8)
        w = shuffle_weight((torch.randn(n, k) * 0.02).to(dtypes.fp8), layout=(16, 16))
        xs = torch.randint(124, 131, (m, k // 32), dtype=torch.uint8)
        ws = torch.randint(122, 127, (n, k // 32), dtype=torch.uint8)
        xs, ws = xs.view(dtypes.fp8_e8m0), ws.view(dtypes.fp8_e8m0)
        factory = mxpsh._gemm_launcher if kind == "mxpsh" else bmm._bound_launcher
        outs = {}
        for kname in (name, name + "_npl"):
            out = torch.empty(m, n, dtype=dtypes.bf16)
            with mock.patch.object(factory, "lazy", wraps=factory.lazy) as spy:
                if kind == "mxpsh":
                    mxpsh.run_gemm_a8w8_mxfp8_gfx950(x, w, xs, ws, out, kname, "1x32")
                else:
                    bmm.run_bmm_a8w8_mxfp8_gfx950(
                        x.view(m, 1, k), w.view(1, n, k), xs.view(m, 1, -1),
                        ws.view(1, n, -1), out.view(m, 1, n), kname,
                    )  # fmt: skip
            preload = {call.args[1] for call in spy.call_args_list}
            assert preload == {not kname.endswith("_npl")}, (kname, preload)
            outs[kname] = out
        assert torch.equal(*outs.values()), f"{name}: _npl changed the output"
    aiter.logger.info(f"_npl: {len(NPL_CASES_GFX950)} kernels run without preload")


def kwave_table_cases():
    """One case per K-wave tile the DSv4.1 mxscale table names, at its smallest-M row
    (M, N, K, w_scale_block): every tile a row can run, at a shape it runs."""
    path = AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE_FILE
    table = pd.read_csv(path)
    table = table[
        (table["gfx"] == "gfx950")
        & table["kernelName"].str.startswith("flydsl_mxfp8_kw_", na=False)
    ].sort_values("M")
    rows = table.drop_duplicates("kernelName")
    assert len(rows), f"no K-wave row in {path}"
    return [
        (int(r.M), int(r.N), int(r.K), r.kernelName, r.w_scale_block)
        for r in rows.itertuples()
    ]


def tuned_shapes():
    table = pd.read_csv(AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_MXFP8_BPRESHUFFLE_FILE)
    table = table[(table["gfx"] == get_gfx()) & (table["cu_num"] == get_cu_num())]
    shapes = list(table[["M", "N", "K"]].itertuples(index=False, name=None))
    if not shapes and get_gfx() == "gfx950":
        return DEFAULT_MNK_GFX950  # not tuned on this machine yet
    return shapes


def summarize(title, rows):
    df = pd.DataFrame(rows)
    aiter.logger.info("%s summary (markdown):\n%s", title, df.to_markdown(index=False))


def main():
    torch.set_default_device("cuda")
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter, description=__doc__
    )
    parser.add_argument(
        "-mnk",
        type=dtypes.str2tuple,
        nargs="*",
        default=None,
        help="""M,N,K shapes; default: every tuned shape of this arch.
        e.g.: -mnk 512,7168,16384 1000,65536,1536""",
    )
    parser.add_argument(
        "-mnk_preshuffled",
        type=dtypes.str2tuple,
        nargs="*",
        default=PRESHUFFLED_MNK,
        help="""M,N,K shapes of the gfx950 8-wave preshuffled-scale check.
        e.g.: -mnk_preshuffled 3001,9856,6144""",
    )
    parser.add_argument(
        "-mnk_public_preshuffled",
        type=dtypes.str2tuple,
        nargs="*",
        default=PUBLIC_PRESHUFFLED_MNK,
        help="""M,N,K shapes timed through the public gemm_a8w8_blockscale_bpreshuffle on
        row-major and pre-shuffled scales (gfx950).
        e.g.: -mnk_public_preshuffled 8192,9856,6144""",
    )
    parser.add_argument(
        "--opus_mnk",
        type=dtypes.str2tuple,
        nargs="*",
        default=DEFAULT_OPUS_MNK,
        help="gfx950 OPUS kid sweep shapes (M % 16, N % 16 keep every layout legal)",
    )
    parser.add_argument(
        "--opus_large_mnk",
        type=dtypes.str2tuple,
        nargs="*",
        default=DEFAULT_OPUS_LARGE_MNK,
        help="gfx950 OPUS shapes with a C of 4 GiB or more",
    )
    parser.add_argument(
        "--opus_large_ab_mnk",
        type=dtypes.str2tuple,
        nargs="*",
        default=DEFAULT_OPUS_LARGE_AB_MNK,
        help="gfx950 OPUS shapes with an A or B of 4 GiB or more",
    )
    parser.add_argument(
        "-l",
        "--layout",
        nargs="*",
        default=OPUS_LAYOUTS,
        choices=OPUS_LAYOUTS,
        help="a8w8_mxfp8 operand layouts (first letter A, second B; T = A stored [K, M], N = B stored [K, N])",
    )
    args = parser.parse_args()

    test_w_scale_layout()
    if get_gfx() not in ("gfx950", "gfx1250"):
        aiter.logger.warning(
            "gemm_a8w8_mxfp8_bpreshuffle unsupported on %s; skipping", get_gfx()
        )
        return
    shapes = args.mnk or tuned_shapes()
    if args.mnk is None and get_gfx() == "gfx950":
        shapes = shapes + RAGGED_K_MNK_GFX950
    summarize("gemm_a8w8_mxfp8_bpreshuffle", [test_gemm(*mnk) for mnk in shapes])
    if get_gfx() == "gfx950":
        from aiter.ops.flydsl.gemm_a8w8_mxfp8_kwave import (
            fits_shape,
            make_mxfp8_kwave_kernel_name,
        )

        test_bad_out_raises()
        test_npl_runs_without_preload()

        cases = [
            (m, n, k, make_mxfp8_kwave_kernel_name(*tile), wsb)
            for wsb, (m, n, k), tile in itertools.product(
                KWAVE_W_SCALE_BLOCKS, KWAVE_MNK_GFX950, KWAVE_TILES_GFX950
            )
            # a tile that cannot run the shape (K split / tile / LDS) is skipped
            if fits_shape(
                m, n, k, dict(zip(("block_m", "block_n", "k_waves", "depth"), tile))
            )
        ]
        assert cases, "no K-wave (shape, tile) pair fits"
        cases += kwave_table_cases()
        cases += [
            (m, n, k, f"flydsl_mxpsh_{tile}_pf_sp", wsb)
            for wsb, (m, n, k, tile) in itertools.product(
                KWAVE_W_SCALE_BLOCKS, SP_CASES_GFX950
            )
        ]
        summarize(
            "gfx950 K-wave / mxpsh _sp backends",
            [test_gemm_gfx950(*case) for case in cases],
        )
        summarize(
            "8-wave preshuffled scales",
            [test_gemm_8wave_preshuffled_scales(*mnk) for mnk in args.mnk_preshuffled],
        )
    if get_gfx() != "gfx950":
        aiter.logger.warning(
            "%s: OPUS MXFP8 1x32 is gfx950 only; skipping it", get_gfx()
        )
        return
    torch.manual_seed(0)
    summarize(
        "OPUS a8w8_mxfp8 / a8w8_mxfp8_bpreshuffle kids",
        [
            test_opus(*c)
            for cases in (
                opus_cases(args.opus_mnk, PLAIN, args.layout),
                opus_cases(args.opus_mnk, BPRESHUFFLE, ["NT"]),
            )
            for c in cases
        ],
    )
    # The tile-aligned and the ragged-N kid of each kind: plain TN (both operands
    # transposed) and the bpreshuffle NT.
    large = [
        c
        for cases in (
            opus_cases(args.opus_large_mnk, PLAIN, ["TN"]),
            opus_cases(args.opus_large_mnk, BPRESHUFFLE, ["NT"]),
        )
        for c in cases
        if opus_registry(c[3])[c[5]].co_variant != "sk"
    ]
    summarize("OPUS MXFP8 1x32 large outputs", [test_opus(*c) for c in large])
    # Both operands row-major (plain NT, bpreshuffle NT) and both stored
    # transposed (plain TN), on the boundary-free and the first boundary kid.
    large_ab = [
        c[:6]
        for cases in (
            opus_cases(args.opus_large_ab_mnk, PLAIN, ["NT", "TN"]),
            opus_cases(args.opus_large_ab_mnk, BPRESHUFFLE, ["NT"]),
        )
        for c in cases
        if opus_registry(c[3])[c[5]].co_variant in ("nob", "np")
        and (opus_registry(c[3])[c[5]].B_M, opus_registry(c[3])[c[5]].B_N) == (256, 256)
    ]
    summarize(
        "OPUS MXFP8 1x32 large operands",
        [test_opus_large_operand(*c) for c in large_ab],
    )
    kids = opus_registry(BPRESHUFFLE)
    # Each row must be one the kid runs (K % (split_k * 256) for split-K):
    # the injected config skips the tuned-row check the real lookup makes.
    np_kid = next(k for k, i in kids.items() if i.co_variant == "np")
    route = [
        (2048, 1536, 7168, np_kid, 0),
        (304, 416, 768, np_kid, 0),
        (304, 416, 1024, next(k for k, i in kids.items() if i.co_variant == "sk"), 2),
    ]
    summarize(
        "gemm_a8w8_mxfp8_bpreshuffle OPUS route", [test_opus_route(*r) for r in route]
    )
    summarize(
        "gemm_a8w8_mxfp8_bpreshuffle OPUS route fallbacks",
        check_opus_route_fallbacks(),
    )
    summarize("OPUS MXFP8 1x32 rejects", check_opus_rejects())
    summarize(
        "gemm_a8w8_mxfp8_opus",
        [
            test_opus_api(*mnk, layout)
            for mnk in args.opus_mnk
            for layout in args.layout
        ],
    )
    summarize("gemm_a8w8_mxfp8_opus checks", check_opus_api())

    # Pin the public GEMM's temporary tuned table after the other GEMM checks.
    pinned = args.mnk_public_preshuffled == PUBLIC_PRESHUFFLED_MNK
    with tempfile.TemporaryDirectory() as directory:
        if pinned:
            pin_public_preshuffled_rows(directory)
        rows = [
            test_public_gemm_preshuffled_scales(*mnk)
            for mnk in args.mnk_public_preshuffled
        ]
    ran = [row["kernelName"] for row in rows]
    # Pinned, every default shape has its row; other shapes read the shipped
    # table, where at least one must name an 8-wave kernel.
    assert all(ran) if pinned else any(ran), (
        "a -mnk_public_preshuffled shape has no 8-wave row, so the "
        f"pre-shuffled path did not run there: {ran}"
    )
    summarize("gemm_a8w8_blockscale_bpreshuffle row-major vs pre-shuffled scales", rows)


if __name__ == "__main__":
    main()
