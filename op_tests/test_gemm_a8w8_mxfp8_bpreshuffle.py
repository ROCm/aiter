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

On gfx950 it also runs the 8-wave kernel with preshuffled
(aiter.ops.shuffle.shuffle_scale, flattened) x/w scales over the shapes given by
-mnk_preshuffled: the result must equal the row-major-scale result bit for bit,
rows of a partial 32-row scale group included. Over -mnk_public_preshuffled it
times the public gemm_a8w8_blockscale_bpreshuffle on the same scales
row-major and pre-shuffled (scales_preshuffled=True), at the shapes whose tuned
row is the 8-wave kernel (mxscale_bpreshuffle_8wave_kernel), bitwise equal.
"""

import argparse
import functools
import itertools
import re
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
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
from aiter.test_common import (
    assertAllclose,
    benchmark,
    checkAllclose,
    perftest,
    run_perftest,
)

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

# gfx950 decsk (decode split-K) rows (M, N, K, tile) on a 1x32 w_scale, which no table row
# uses (the table cases cover the 32x32 tiles): 1, 2 and 3 16-column tiles a MFMA wave
# (the shuffled W-scale half shift), M not a multiple of the tile.
DECSK_1X32_CASES_GFX950 = [
    (288, 1792, 5120, "t144x64x128_w1x4_sk4_bd2"),
    (250, 5120, 8192, "t96x128x128_w1x4_sk2_bd2"),
    (720, 4608, 5120, "t144x192x128_w1x4_sk2_bd1"),
]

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


def run_torch(x, x_scale, weight, w_scale, w_block=(128, 128), x_block=32):
    """fp32 reference from row-major 1 x x_block A-scales and w_block B-scales."""
    m, k = x.shape
    n = weight.shape[0]
    x_scale = torch.exp2(x_scale.view(torch.uint8).float() - 127)
    x = (x.float().view(m, k // x_block, x_block) * x_scale[..., None]).view(m, k)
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
    libtype, kernel_name, splitk = _get_mxfp8_bpreshuffle_config(m, n, k)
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


def _random_e8m0(shape):
    return torch.randint(124, 130, shape, dtype=torch.uint8).view(dtypes.fp8_e8m0)


def test_gemm_8wave_int64_modes():
    """Tile-rebased pointers preserve every scale layout, stride, and split-K."""
    from aiter.ops.flydsl.gemm_a8w8_mxfp8_8wave import (
        flydsl_mxfp8_8wave_gemm,
        tail_split_n1,
    )

    m, n, k = 513, 512, 1280
    x = torch.randn(m, k).to(dtypes.fp8)
    weight = (torch.randn(n, k) * 0.02).to(dtypes.fp8)
    weight_shuffled = shuffle_weight(weight, layout=(16, 16))
    xs = _random_e8m0((m, k // 32))
    ws = _random_e8m0((n, k // 32))
    ref = run_torch(x, xs, weight, ws, (1, 32))

    storage = torch.empty((m, n + 32), dtype=dtypes.bf16)
    out = storage[:, :n]
    flydsl_mxfp8_8wave_gemm(x, weight_shuffled, xs, ws, out)
    assert checkAllclose(ref, out.float(), rtol=2e-2, atol=2e-2) == 0

    graph_out = torch.empty((m, n), dtype=dtypes.bf16)
    flydsl_mxfp8_8wave_gemm(x, weight_shuffled, xs, ws, graph_out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flydsl_mxfp8_8wave_gemm(x, weight_shuffled, xs, ws, graph_out)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, graph_out)

    ws32 = _random_e8m0((n // 32, k // 32))
    out32 = torch.empty((m, n), dtype=dtypes.bf16)
    flydsl_mxfp8_8wave_gemm(x, weight_shuffled, xs, ws32, out32, w_scale_block="32x32")
    assert (
        checkAllclose(
            run_torch(x, xs, weight, ws32, (32, 32)),
            out32.float(),
            rtol=2e-2,
            atol=2e-2,
        )
        == 0
    )

    xs128_logical = _random_e8m0((m, k // 128))
    xs128 = xs128_logical.T.contiguous().view(m, k // 128)
    ws128 = _random_e8m0((n // 128, k // 128))
    x128 = (
        x.float().view(m, k // 128, 128)
        * torch.exp2(xs128_logical.view(torch.uint8).float() - 127)[..., None]
    ).view(m, k)
    w128 = weight.float().view(n // 128, 128, k // 128, 128)
    w128 *= torch.exp2(ws128.view(torch.uint8).float() - 127)[:, None, :, None]
    out128 = torch.empty((m, n), dtype=dtypes.bf16)
    flydsl_mxfp8_8wave_gemm(
        x, weight_shuffled, xs128, ws128, out128, w_scale_block="128x128"
    )
    assert (
        checkAllclose(x128 @ w128.view(n, k).T, out128.float(), rtol=2e-2, atol=2e-2)
        == 0
    )

    m, n, k = 3328, 6144, 1024
    x = torch.randn(m, k).to(dtypes.fp8)
    weight = (torch.randn(n, k) * 0.02).to(dtypes.fp8)
    xs = _random_e8m0((m, k // 32))
    ws = _random_e8m0((n, k // 32))
    assert tail_split_n1(m, n, k, 4, False, "1x32") is not None
    split_storage = torch.empty((m, n + 32), dtype=dtypes.bf16)
    out_split = split_storage[:, :n]
    flydsl_mxfp8_8wave_gemm(
        x,
        shuffle_weight(weight, layout=(16, 16)),
        xs,
        ws,
        out_split,
        xcd_swizzle=0,
        n_split=4,
    )
    assert (
        checkAllclose(
            run_torch(x, xs, weight, ws, (1, 32)),
            out_split.float(),
            rtol=2e-2,
            atol=2e-2,
        )
        == 0
    )


def test_mxscale_fused_splitk_workspace_layout():
    """The _fsk producer and its in-kernel reducer share the tile-major layout."""
    from aiter.ops.flydsl.mxscale_preshuffle_kernels import (
        flydsl_mxscale_preshuffle_gemm,
    )

    m, n, k = 80, 256, 1024
    x = torch.randn(m, k).to(dtypes.fp8)
    weight = (torch.randn(n, k) * 0.02).to(dtypes.fp8)
    weight_shuffled = shuffle_weight(weight, layout=(16, 16))
    xs = _random_e8m0((m, k // 32))
    ws = _random_e8m0((n, k // 32))
    ref = run_torch(x, xs, weight, ws, (1, 32))
    common = {
        "a_dtype": "fp8",
        "b_dtype": "fp8",
        "tile_m": 32,
        "tile_n": 32,
        "tile_k": 256,
        "waves_per_eu": 2,
        "xcd_swizzle": 0,
        "split_k": 4,
        "a_scale_block": "1x32",
        "b_scale_block": "1x32",
        "a_scale_layout": "row",
        "b_scale_layout": "row",
    }

    external = torch.empty((m, n), dtype=dtypes.bf16)
    flydsl_mxscale_preshuffle_gemm(
        x, weight_shuffled, xs, ws, external, fused_split_k=False, **common
    )
    assert checkAllclose(ref, external.float(), rtol=2e-2, atol=2e-2) == 0
    for l2_reduce in (False, True):
        fused = torch.empty_like(external)
        flydsl_mxscale_preshuffle_gemm(
            x,
            weight_shuffled,
            xs,
            ws,
            fused,
            fused_split_k=True,
            l2_reduce=l2_reduce,
            **common,
        )
        assert torch.equal(fused, external)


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


# (scale block, kernelName without _fsk, N, K): the generic kernel at split_k 2/4/8,
# a one-row tile, clusters along M and N next to the K-split cluster, and the _cp4
# and _qe_nlb modes of the K3 rows. The last seven have no row-stripe epilogue (split_k
# 3/5/6/7, a 16-row tile at 8, two waves) and reduce on split 0; K tiles that split_k
# does not divide (28 over 5, 8 or 6, 33 over 5, 14 over 3) split unevenly and have no
# unfused twin. In the clustered ones (33 over 5, 14 over 3) the shorter splits shift
# their loop cluster barriers so that every split takes the same number.
FUSED_SPLITK_CASES = (
    (
        128,
        "flydsl_mxfp8_128_bpreshuffle_wmma_t32x64x256_mw1_nw4_nb3_sk2_cm1_cn1",
        1536,
        7168,
    ),
    (
        128,
        "flydsl_mxfp8_128_bpreshuffle_wmma_t16x128x256_mw1_nw4_nb3_sk4_cm1_cn1",
        2176,
        7168,
    ),
    (
        128,
        "flydsl_mxfp8_128_bpreshuffle_wmma_t64x128x128_mw2_nw2_nb4_sk8_cm1_cn1",
        6400,
        7168,
    ),
    (
        128,
        "flydsl_mxfp8_128_bpreshuffle_wmma_t64x128x256_mw2_nw2_nb3_sk2_cm2_cn1",
        1536,
        4096,
    ),
    (
        128,
        "flydsl_mxfp8_128_bpreshuffle_wmma_t32x64x256_mw1_nw4_nb3_sk4_cm1_cn2",
        1536,
        4096,
    ),
    (
        128,
        "flydsl_mxfp8_128_bpreshuffle_wmma_t64x64x256_mw2_nw2_nb4_sk4_cm2_cn2_cp4",
        1536,
        7168,
    ),
    (
        128,
        "flydsl_mxfp8_128_bpreshuffle_wmma_t64x128x256_mw1_nw4_nb4_sk4_cm1_cn1_qe_nlb",
        1536,
        7168,
    ),
    (
        32,
        "flydsl_mxfp8_32_bpreshuffle_wmma_t32x64x256_mw1_nw4_nb3_sk4_cm1_cn1",
        1536,
        7168,
    ),
    (
        32,
        "flydsl_mxfp8_32_bpreshuffle_wmma_t64x128x128_mw2_nw2_nb4_sk2_cm2_cn1",
        1536,
        4096,
    ),
    (
        128,
        "flydsl_mxfp8_128_bpreshuffle_wmma_t16x64x256_mw1_nw4_nb4_sk7_cm1_cn1",
        1536,
        7168,
    ),
    (
        128,
        "flydsl_mxfp8_128_bpreshuffle_wmma_t16x64x256_mw1_nw4_nb4_sk5_cm1_cn1",
        1536,
        7168,
    ),
    (
        128,
        "flydsl_mxfp8_128_bpreshuffle_wmma_t64x32x128_mw2_nw2_nb4_sk5_cm1_cn2",
        7168,
        4224,
    ),
    (
        128,
        "flydsl_mxfp8_128_bpreshuffle_wmma_t32x32x512_mw2_nw2_nb3_sk3_cm1_cn4",
        2048,
        7168,
    ),
    (
        128,
        "flydsl_mxfp8_128_bpreshuffle_wmma_t16x64x256_mw1_nw4_nb3_sk8_cm1_cn1",
        1536,
        7168,
    ),
    (
        128,
        "flydsl_mxfp8_128_bpreshuffle_wmma_t32x64x256_mw1_nw2_nb4_sk2_cm1_cn1",
        1536,
        7168,
    ),
    (
        32,
        "flydsl_mxfp8_32_bpreshuffle_wmma_t32x64x256_mw1_nw4_nb3_sk6_cm1_cn1",
        1536,
        7168,
    ),
    (
        128,
        "flydsl_mxfp8_128_bpreshuffle_wmma_t32x64x256_mw1_nw4_nb3_sk8_cm1_cn1",
        1536,
        7168,
    ),
)
# M of each case: a single row, ragged tiles, and a tile count cluster_m divides or not.
FUSED_SPLITK_M = (1, 7, 33, 300, 640)
# (kernelName, N, K): the sk1 _qe kernels of the K3 rows.
MX128_DIRECT_CASES = (
    (
        "flydsl_mxfp8_128_bpreshuffle_wmma_t64x128x512_mw1_nw4_nb3_sk1_cm1_cn1_qe",
        2176,
        7168,
    ),
    (
        "flydsl_mxfp8_128_bpreshuffle_wmma_t128x128x256_mw2_nw2_nb4_sk1_cm1_cn2_qe",
        7168,
        1536,
    ),
)


def _fused_splitk_operands(block, m, n, k):
    """(xq, x_scale, weight, w_scale) with a 1 x block A scale, and a 128 x 128
    (block 128) or 32 x 32 (block 32) weight scale."""
    x = torch.randn(m, k, dtype=dtypes.bf16)
    xq, x_scale = per_group_quant_hip(
        x, quant_dtype=dtypes.fp8, group_size=block, scale_type=dtypes.fp8_e8m0
    )
    weight = (torch.randn(n, k) * 0.02).to(dtypes.fp8)
    w_scale = torch.randint(122, 127, (n // block, k // block), dtype=torch.uint8)
    return xq, x_scale, weight, w_scale.view(dtypes.fp8_e8m0)


@perftest()
def run_flydsl(entry, xq, x_scale, weight_shuffle, w_scale, out, kernel_name, **kw):
    return entry(xq, weight_shuffle, x_scale, w_scale, out, kernel_name, **kw)


@benchmark()
def test_fused_splitk(block, kernel_name, m, n, k):
    """The generic kernel's fused split-K gives the bytes of its unfused twin (where K
    divides evenly), and really skips the reduce kernel, eagerly and under graph replay.
    """
    from aiter.ops.flydsl import mxfp8_bpreshuffle_gemm_gfx1250 as flydsl_gemm

    flydsl_gemm._lazy_import()
    mx128 = block == 128
    entry = (
        flydsl_gemm.run_gemm_a8w8_mxfp8_128_bpreshuffle_gfx1250
        if mx128
        else flydsl_gemm.run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250
    )
    kw = {} if mx128 else {"w_scale_32x32": True}
    xq, x_scale, weight, w_scale = _fused_splitk_operands(block, m, n, k)
    ref = run_torch(xq, x_scale, weight, w_scale, (block, block), x_block=block)
    if mx128:  # the kernel reads the A scale as K-major storage of an (M, K/128) view
        x_scale = x_scale.t().contiguous().view(*x_scale.shape)
    w_shuf = shuffle_weight(weight, layout=(16, 16))
    reduces = {}

    def launch(name):
        out = torch.full((m, n), float("nan"), dtype=dtypes.bf16)
        with mock.patch.object(
            flydsl_gemm.splitk_reduce_launcher,
            "lazy",
            wraps=flydsl_gemm.splitk_reduce_launcher.lazy,
        ) as reduce:
            res, us = run_flydsl(entry, xq, x_scale, w_shuf, w_scale, out, name, **kw)
        reduces[name] = reduce.call_count
        return res, us

    fused, us_fused = launch(kernel_name + "_fsk")
    assert reduces[kernel_name + "_fsk"] == 0, reduces
    err = assertAllclose(
        ref, fused.float(), tol_err_ratio=0, msg=f"M={m} N={n} K={k} fused: "
    )
    tile_k, split_k = map(int, re.search(r"x(\d+)_mw.*_sk(\d+)_", kernel_name).groups())
    us_unfused = None
    if k % (split_k * tile_k) == 0:
        unfused, us_unfused = launch(kernel_name)
        assert reduces[kernel_name] > 0, reduces
        assert torch.equal(fused, unfused), f"{kernel_name}: fused != unfused at M={m}"

    out = torch.full((m, n), float("nan"), dtype=dtypes.bf16)
    entry(xq, w_shuf, x_scale, w_scale, out, kernel_name + "_fsk", **kw)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        entry(xq, w_shuf, x_scale, w_scale, out, kernel_name + "_fsk", **kw)
    out.fill_(float("nan"))
    graph.replay()
    assert torch.equal(out, fused), f"{kernel_name}: graph replay differs at M={m}"
    flops, nbytes = 2 * m * n * k, m * k + n * k + m * n * 2
    return {
        "unfused us": us_unfused and round(us_unfused, 2),
        "fused us": round(us_fused, 2),
        "fused TFLOPS": round(flops / us_fused / 1e6, 1),
        "fused TB/s": round(nbytes / us_fused / 1e6, 2),
        "fused err": err,
    }


# (kernelName, N, K, M list): compute kernels whose last group of N tiles is partial
# (bounded_n; ps2 at nb2 / nb4 stores C per wave), clusters of 3 / 5 M tiles, M below
# the tile, A scale rows off a 16-byte boundary (M 77, 253, 301, 777), and generic
# tiles of 160 / 192 rows.
BOUNDED_CASES = (
    (
        "flydsl_mxfp8_128_bpreshuffle_compute_wmma_t256x256x128_mw2_nw2_nb4_sk1_cm1_cn2",
        1152,
        1536,
        (256, 300, 777),
    ),
    (
        "flydsl_mxfp8_128_bpreshuffle_compute_wmma_t256x256x128_mw2_nw2_nb4_sk1_cm1_cn2_ps2",
        1920,
        1536,
        (256, 300),
    ),
    (
        "flydsl_mxfp8_128_bpreshuffle_compute_wmma_t256x256x128_mw2_nw2_nb2_sk1_cm2_cn1_ps2",
        1152,
        1536,
        (300, 777),
    ),
    (
        "flydsl_mxfp8_128_bpreshuffle_compute_wmma_t128x256x128_mw2_nw2_nb3_sk1_cm1_cn1_ps2",
        1152,
        1536,
        (77, 128, 300),
    ),
    (
        "flydsl_mxfp8_128_bpreshuffle_compute_wmma_t256x256x128_mw2_nw2_nb4_sk1_cm1_cn4",
        2176,
        7168,
        (100, 253, 256, 1000),
    ),
    (
        "flydsl_mxfp8_128_bpreshuffle_compute_wmma_t128x128x128_mw2_nw2_nb4_sk1_cm3_cn1",
        2176,
        7168,
        (300, 301, 384),
    ),
    (
        "flydsl_mxfp8_128_bpreshuffle_wmma_t32x128x128_mw2_nw2_nb2_sk1_cm5_cn1",
        12288,
        128,
        (160, 33),
    ),
    (
        "flydsl_mxfp8_128_bpreshuffle_wmma_t64x128x256_mw2_nw2_nb3_sk1_cm3_cn1",
        2048,
        1536,
        (192, 300),
    ),
    (
        "flydsl_mxfp8_128_bpreshuffle_wmma_t160x256x128_mw2_nw2_nb4_sk1_cm1_cn1",
        2048,
        7168,
        (129, 160, 300),
    ),
    (
        "flydsl_mxfp8_128_bpreshuffle_wmma_t192x256x128_mw2_nw2_nb4_sk1_cm1_cn1",
        2048,
        7168,
        (161, 192),
    ),
)


def test_mx128_kernel_direct(kernel_name, m, n, k):
    """An explicitly named sk1 mx128 kernel matches the reference, writes nothing outside
    its M x N output, launches no reduce kernel, and replays bitwise under a CUDA graph.
    """
    from aiter.ops.flydsl import mxfp8_bpreshuffle_gemm_gfx1250 as flydsl_gemm

    flydsl_gemm._lazy_import()
    entry = flydsl_gemm.run_gemm_a8w8_mxfp8_128_bpreshuffle_gfx1250
    xq, x_scale, weight, w_scale = _fused_splitk_operands(128, m, n, k)
    ref = run_torch(xq, x_scale, weight, w_scale, (128, 128), x_block=128)
    x_scale = x_scale.t().contiguous().view(*x_scale.shape)
    w_shuf = shuffle_weight(weight, layout=(16, 16))

    # A store past column N lands in the next row, past the last row in a guard row.
    guarded = torch.full((m + 2, n), float("nan"), dtype=dtypes.bf16)
    out = guarded[1 : m + 1]
    with mock.patch.object(
        flydsl_gemm.splitk_reduce_launcher,
        "lazy",
        wraps=flydsl_gemm.splitk_reduce_launcher.lazy,
    ) as reduce:
        entry(xq, w_shuf, x_scale, w_scale, out, kernel_name)
    assert reduce.call_count == 0, f"{kernel_name}: sk1 launched a reduce kernel"
    err = assertAllclose(
        ref, out.float(), tol_err_ratio=0, msg=f"M={m} N={n} K={k} {kernel_name}: "
    )
    assert guarded[[0, -1]].isnan().all(), f"{kernel_name}: wrote outside M={m} N={n}"

    eager = out.clone()
    out.fill_(float("nan"))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        entry(xq, w_shuf, x_scale, w_scale, out, kernel_name)
    graph.replay()
    assert torch.equal(out, eager), f"{kernel_name}: graph replay differs at M={m}"
    return {"err": err}


def test_mx32_bounded_n_32x32():
    """MX32 32x32 compute with partial N (not divisible by tile_n) must use bounded_n,
    not N_PAD, so the store bounds n_cols are defined and output is exact."""
    from aiter.ops.flydsl import mxfp8_bpreshuffle_gemm_gfx1250 as flydsl_gemm

    flydsl_gemm._lazy_import()
    kernel_name = (
        "flydsl_mxfp8_32_bpreshuffle_compute_wmma_"
        "t256x256x128_mw2_nw2_nb4_sk1_cm1_cn2"
    )
    m, n, k = 256, 384, 1536
    xq, x_scale, weight, w_scale = _fused_splitk_operands(32, m, n, k)
    ref = run_torch(xq, x_scale, weight, w_scale, (32, 32), x_block=32)
    w_shuf = shuffle_weight(weight, layout=(16, 16))
    guarded = torch.full((m + 2, n), float("nan"), dtype=dtypes.bf16)
    out = guarded[1 : m + 1]
    flydsl_gemm.run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250(
        xq, w_shuf, x_scale, w_scale, out, kernel_name, w_scale_32x32=True
    )
    assertAllclose(
        ref, out.float(), tol_err_ratio=0, msg=f"MX32 bounded_n M={m} N={n} K={k}: "
    )
    assert guarded[[0, -1]].isnan().all(), f"{kernel_name}: wrote outside M={m} N={n}"


def test_fused_splitk_whole_row_passes():
    """The epilogue stores whole passes of rows_per_iter * unroll rows: a 192x256 tile with
    two splits would leave 32 of 96 rows of every stripe unwritten, so it must not take
    the row-stripe epilogue (the 96 rows of a split are not a whole number of 64-row
    passes); split 0 sums the tile instead.
    """
    from aiter.ops.flydsl import mxfp8_bpreshuffle_gemm_gfx1250 as flydsl_gemm
    from aiter.ops.flydsl.kernels import splitk_fused_epilogue_gfx1250 as epilogue

    flydsl_gemm._lazy_import()
    assert (flydsl_gemm._FUSED_UNROLL, flydsl_gemm._FUSED_MAX_PARTIAL_VECTORS) == (
        epilogue.UNROLL,
        epilogue.MAX_PARTIAL_VECTORS,
    )
    assert not flydsl_gemm.fused_splitk_ok(192, 256, 2, 2, 1, 1, 2)
    # The epilogue sizes its load batch per 128 threads: two waves must not fuse.
    assert not flydsl_gemm.fused_splitk_ok(32, 64, 1, 2, 1, 1, 2)
    m, n, k = 192, 256, 1024
    name = "flydsl_mxfp8_128_bpreshuffle_wmma_t192x256x128_mw2_nw2_nb2_sk2_cm1_cn1_fsk"
    xq, x_scale, weight, w_scale = _fused_splitk_operands(128, m, n, k)
    ref = run_torch(xq, x_scale, weight, w_scale, (128, 128), x_block=128)
    x_scale = x_scale.t().contiguous().view(*x_scale.shape)
    out = torch.full((m, n), float("nan"), dtype=dtypes.bf16)
    flydsl_gemm.run_gemm_a8w8_mxfp8_128_bpreshuffle_gfx1250(
        xq, shuffle_weight(weight, layout=(16, 16)), x_scale, w_scale, out, name
    )
    assertAllclose(ref, out.float(), tol_err_ratio=0, msg=f"{name}: ")


def test_fused_splitk_large_row_stride():
    """A split_k 2 stripe past 4 GiB of Out takes rank0, not the 32-bit lean epilogue."""
    from aiter.ops.flydsl import mxfp8_bpreshuffle_gemm_gfx1250 as flydsl_gemm

    flydsl_gemm._lazy_import()
    m, n, k, ldc = 8, 128, 1024, 1 << 29
    assert not flydsl_gemm.lean_stripe_fits(32, 2, ldc)
    name = "flydsl_mxfp8_128_bpreshuffle_wmma_t32x64x256_mw1_nw4_nb2_sk2_cm1_cn1_fsk"
    xq, x_scale, weight, w_scale = _fused_splitk_operands(128, m, n, k)
    ref = run_torch(xq, x_scale, weight, w_scale, (128, 128), x_block=128)
    x_scale = x_scale.t().contiguous().view(*x_scale.shape)
    out = torch.full(((m - 1) * ldc + n,), float("nan"), dtype=dtypes.bf16)
    out = out.as_strided((m, n), (ldc, 1))
    flydsl_gemm.run_gemm_a8w8_mxfp8_128_bpreshuffle_gfx1250(
        xq, shuffle_weight(weight, layout=(16, 16)), x_scale, w_scale, out, name
    )
    assertAllclose(ref, out.float(), tol_err_ratio=0, msg=f"{name} ldc={ldc}: ")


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
    from aiter.ops.flydsl.gemm_a8w8_mxfp8_decode import (
        parse_mxfp8_decsk_kernel_name,
        parse_mxfp8_kwave_kernel_name,
    )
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
        decsk = parse_mxfp8_decsk_kernel_name(kernel) is not None
        assert decsk or parse_mxfp8_kwave_kernel_name(kernel) is not None, kernel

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
    from aiter.ops.flydsl import gemm_a8w8_mxfp8_decode as decode_mod

    for cname, kname in {"kernel": kernel, "baseline": baseline}.items():
        out = outs[cname] = nan_out.clone()
        # the dispatcher falls back to the mxpsh heuristic when a K-wave row does not
        # run the shape: the K-wave (or decsk) entry must actually have run (and only
        # for it)
        with mock.patch.object(
            decode_mod,
            "run_gemm_a8w8_mxfp8_kwave",
            wraps=decode_mod.run_gemm_a8w8_mxfp8_kwave,
        ) as kwave_spy, mock.patch.object(
            decode_mod,
            "run_gemm_a8w8_mxfp8_decsk",
            wraps=decode_mod.run_gemm_a8w8_mxfp8_decsk,
        ) as decsk_spy:
            _, us = run_perftest(
                run_gemm_a8w8_mxfp8_gfx950,
                x, wsh, xs, ws, out, kname, w_scale_block,
                num_iters=20, num_warmup=3,
            )  # fmt: skip
        ran_kwave = kwave_spy.call_count + decsk_spy.call_count > 0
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
    if not sp and decsk:
        # the split-K sum runs in split order whichever workgroup arrives last
        for _ in range(3):
            got = nan_out.clone()
            run_gemm_a8w8_mxfp8_gfx950(x, wsh, xs, ws, got, kernel, w_scale_block)
            same.append((got, outs["kernel"]))
    if sp:
        for _ in range(5):
            got = nan_out.clone()
            run_gemm_a8w8_mxfp8_gfx950(x, wsh, xs, ws, got, kernel, w_scale_block)
            same.append((got, outs["baseline"]))
    if not sp and w_scale_block == "1x32":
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


# decsk rows for the CUDA-graph test, first that fits the device: RT 13 at grid 240, then
# grid 128 for a CU-partitioned gfx950 (a decsk grid stays within the CU count)
DECSK_GRAPH_CASES_GFX950 = [
    (590, 5120, 8192, "t208x128x128_w1x4_sk2_bd1"),
    (64, 1792, 5120, "t64x64x128_w1x4_sk4_bd2"),
]


def decsk_fits(m, n, k, name):
    """A decsk kernelName runs (m, n, k) on this device (grid within its CU count), else the
    dispatcher would run the heuristic tile instead."""
    from aiter.ops.flydsl.gemm_a8w8_mxfp8_decode import (
        fits_shape_decsk,
        parse_mxfp8_decsk_kernel_name,
    )

    cfg = parse_mxfp8_decsk_kernel_name(name)
    return cfg is not None and fits_shape_decsk(m, n, k, cfg)


def decsk_operands(m, n, k, seed):
    """fp8 A, shuffled fp8 W, e8m0 x_scale and 32x32 w_scale of one decsk case."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (torch.randn(m, k, generator=g) * 2).to(dtypes.fp8)
    w = shuffle_weight(
        (torch.randn(n, k, generator=g) * 2).to(dtypes.fp8), layout=(16, 16)
    )
    xs, ws = (
        torch.randint(122, 133, shape, dtype=torch.uint8, generator=g).view(
            dtypes.fp8_e8m0
        )
        for shape in ((m, k // 32), (n // 32, k // 32))
    )
    return x, w, xs, ws


def nan_out(m, n):
    return torch.full((m, n), float("nan"), dtype=dtypes.bf16)


def bits_equal(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def decsk_ref_calls(cases, seed, what):
    """(kernelName, operands, eager output) of each (M, N, K, tile) case whose grid fits
    the device, on the current stream; ``what`` names the test in the skip logs."""
    from aiter.ops.flydsl.mxscale_preshuffle_kernels import run_gemm_a8w8_mxfp8_gfx950

    calls = []
    for m, n, k, tile in cases:
        name = f"flydsl_mxfp8_decsk_{tile}"
        if not decsk_fits(m, n, k, name):
            aiter.logger.info(f"{what}: {name} skipped, grid over the device")
            continue
        args = decsk_operands(m, n, k, seed)
        ref = torch.empty(m, n, dtype=dtypes.bf16)
        run_gemm_a8w8_mxfp8_gfx950(*args, ref, name, "32x32")
        calls.append((name, args, ref))
    if not calls:
        aiter.logger.info(f"{what}: skipped, no case fits this device")
    return calls


def rerun_bitwise(calls, rounds):
    """``rounds`` rounds of the ``decsk_ref_calls`` calls in turn, each bitwise equal to its
    eager output."""
    from aiter.ops.flydsl.mxscale_preshuffle_kernels import run_gemm_a8w8_mxfp8_gfx950

    for j in range(rounds):
        for name, args, ref in calls:
            out = nan_out(*ref.shape)
            run_gemm_a8w8_mxfp8_gfx950(*args, out, name, "32x32")
            torch.cuda.synchronize()
            assert bits_equal(out, ref), (name, j)


def test_decsk_graph_replay():
    """A decsk row captured in a CUDA graph twice (its epoch counters advance on every
    launch), replayed three times, then run eagerly on the capture stream: every output
    bitwise equal to the eager call. With the counters created by an eager call on the
    capture stream first (warm), and, where torch can allocate inside a capture (2.10+),
    created inside the capture (cold: that graph's own set, zeroed on every replay; an
    eager call between the capture and the first replay runs on a set of its own). Warm
    too, the capture gets a set of its own there, so a replay on another stream
    overlapping eager calls on the capture stream stays bitwise equal. Where torch cannot
    (before 2.10; emulated on 2.10+), a capture on a stream that ran no decsk call declines
    decsk and runs the heuristic tile instead of raising. Runs the first
    ``DECSK_GRAPH_CASES_GFX950`` row the device fits; skipped if none does."""
    from aiter.ops.flydsl import gemm_a8w8_mxfp8_decode as decode_mod
    from aiter.ops.flydsl.mxscale_preshuffle_kernels import run_gemm_a8w8_mxfp8_gfx950
    from aiter.utility import graph_alloc

    fit = [
        c
        for c in DECSK_GRAPH_CASES_GFX950
        if decsk_fits(*c[:3], f"flydsl_mxfp8_decsk_{c[3]}")
    ]
    if not fit:
        aiter.logger.info("decsk CUDA-graph replay: skipped, no case fits this device")
        return
    m, n, k, tile = fit[0]
    name = f"flydsl_mxfp8_decsk_{tile}"
    operands = decsk_operands(m, n, k, 1)

    def run(out, kname=name):
        run_gemm_a8w8_mxfp8_gfx950(*operands, out, kname, "32x32")

    def run_on(stream, *outs):  # eager calls on ``stream``, after the current stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for o in outs:
                run(o)
        torch.cuda.synchronize()

    ref = torch.empty(m, n, dtype=dtypes.bf16)
    run(ref)
    torch.cuda.synchronize()

    def same(*outs):
        return all(bits_equal(o, ref) for o in outs)

    sets = []  # data_ptr of every counter set a decsk call ran with
    real = decode_mod._decsk_counters

    def spy(*args):
        cnt = real(*args)
        sets.append(cnt.data_ptr())
        return cnt

    # torch < 2.10 cannot allocate a persistent buffer inside a capture: warm only
    for warm in (True, False) if graph_alloc.ROUTES_INSIDE_CAPTURE else (True,):
        outs = [nan_out(m, n) for _ in range(2)]
        stream = torch.cuda.Stream()
        if warm:
            run_on(stream, outs[0])
        graph = torch.cuda.CUDAGraph()
        sets.clear()
        with mock.patch.object(decode_mod, "_decsk_counters", spy):
            with torch.cuda.graph(graph, stream=stream):
                for o in outs:
                    run(o)
            if not warm:
                # Before the first replay the captured set holds whatever the memory
                # held (its zeroing only runs on replay), so an eager call must get a
                # set of its own; on stale counters it could reduce unstored partials.
                eager = nan_out(m, n)
                run_on(stream, eager)
                assert sets[-1] not in sets[:-1], "eager call used the captured set"
                assert same(eager), (name, "eager before the first replay")
        if warm:
            eager_set = decode_mod._DECSK_COUNTERS.get(
                (torch.cuda.current_device(), stream.cuda_stream, None)
            )
            if graph_alloc.ROUTES_INSIDE_CAPTURE:
                assert eager_set.data_ptr() not in sets, "capture used the eager set"
        for _ in range(3):
            for o in outs:
                o.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            assert same(*outs), (name, warm)
        if warm and graph_alloc.ROUTES_INSIDE_CAPTURE:
            # replay on another stream while eager calls run on the capture stream
            other = torch.cuda.Stream()
            eagers = [nan_out(m, n) for _ in range(4)]
            for o in outs:
                o.fill_(float("nan"))
            torch.cuda.synchronize()
            with torch.cuda.stream(other):
                graph.replay()
            with torch.cuda.stream(stream):
                for e in eagers:
                    run(e)
            torch.cuda.synchronize()
            assert same(*outs), (name, "replay overlapping eager")
            assert same(*eagers), (name, "eager overlapping replay")
        outs[0].fill_(float("nan"))
        run_on(stream, outs[0])
        assert same(outs[0]), (name, warm, "eager after replays")

    # torch < 2.10, cold: no counter set can be allocated inside the capture, so the
    # dispatcher declines decsk and captures the heuristic tile (the untuned call's)
    heur = torch.empty(m, n, dtype=dtypes.bf16)
    run(heur, None)
    out = nan_out(m, n)
    stream, graph = torch.cuda.Stream(), torch.cuda.CUDAGraph()
    stream.wait_stream(torch.cuda.current_stream())
    spy = mock.patch.object(
        decode_mod,
        "run_gemm_a8w8_mxfp8_decsk",
        wraps=decode_mod.run_gemm_a8w8_mxfp8_decsk,
    )
    old_torch = mock.patch.object(graph_alloc, "ROUTES_INSIDE_CAPTURE", False)
    with old_torch, spy as decsk_spy, torch.cuda.graph(graph, stream=stream):
        run(out)
    assert decsk_spy.call_count == 0, "decsk ran in a capture with no counter set"
    for _ in range(2):
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert bits_equal(out, heur), name
    modes = "warm and cold" if graph_alloc.ROUTES_INSIDE_CAPTURE else "warm"
    aiter.logger.info(
        f"decsk CUDA-graph replay ({name}, {modes} capture; torch < 2.10 cold capture "
        "falls back to the heuristic tile): OK"
    )


def _stall_blocker():
    """A kernel standing in for a persistent / communication kernel that waits on work queued
    after a decsk GEMM: each workgroup takes all of a CU's LDS (one a CU), counts itself in
    SEEN[0], polls FLAG until it is set or ``polls`` polls run out, and counts a run-out in
    SEEN[1]."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.expr.typing import T

    @fx.struct
    class Shared:
        hold: fx.Array[fx.Uint8, 160 * 1024, 16]

    @flyc.kernel(name="decsk_stall_blocker", known_block_size=[64, 1, 1])
    def kernel(arg_flag: fx.Int64, arg_seen: fx.Int64, polls: fx.Int32):
        smem = fx.SharedAllocator().allocate(Shared).peek()

        def add(addr, v):  # the old value
            ptr = fx.PointerType.get(
                T.i32, address_space=fx.AddressSpace.Global, alignment=4
            )
            return fx.llvm.atomic_add(fx.inttoptr(ptr, addr), fx.Int32(v),
                                      syncscope=fx.rocdl.SyncScope.Agent)  # fmt: skip

        if fx.thread_idx.x == 0:
            fx.ptr_store(fx.Int32(0), fx.recast_iter(fx.Int32, smem.hold.ptr))
            add(arg_seen, 1)
            v = add(arg_flag, 0)
            n = fx.Int32(0)
            while (v == 0) & (n < polls):
                fx.rocdl.s_sleep(64)
                v = add(arg_flag, 0)
                n = n + 1
            if v == 0:
                add(arg_seen + fx.Int64(4), 1)

    @flyc.jit
    def launch(
        FLAG: fx.Tensor,
        SEEN: fx.Tensor,
        polls: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            fx.Int64(fx.ptrtoint(fx.get_iter(FLAG))), fx.Int64(fx.ptrtoint(fx.get_iter(SEEN))), polls
        ).launch(grid=(fx.Int64(grid), 1, 1), block=(64, 1, 1), stream=stream)  # fmt: skip

    return launch


def test_decsk_no_stall(m=96, n=5120, k=8192, tile="t96x128x128_w1x4_sk2_bd2"):
    """A decsk call must finish while another kernel holds every CU but one per XCD and waits
    on a flag set only after the call (a wait cycle for any split that waits for another: the
    blocker waits on the GEMM, and the GEMM's splits share an XCD with one free CU, so they
    run one after another). An early split looks at the arrival word a bounded number of
    times, then hands its block to the late one and leaves, so the hand-off path runs here.
    Checks the call finished before the blocker ran out of polls, bitwise equal to an
    unblocked call. Full 256-CU MI355X only (8 XCDs); skipped where a GEMM whose workgroups
    never wait cannot finish under the same blocker either (the dispatcher left an XCD with
    no free CU, so no wait cycle forms)."""
    from aiter.ops.flydsl.mxscale_preshuffle_kernels import run_gemm_a8w8_mxfp8_gfx950

    cus = torch.cuda.get_device_properties(0).multi_processor_count
    if cus != 256:
        aiter.logger.info(f"decsk no-stall: skipped on {cus} CUs")
        return
    name = f"flydsl_mxfp8_decsk_{tile}"
    operands = decsk_operands(m, n, k, 2)
    ref = torch.empty(m, n, dtype=dtypes.bf16)
    run_gemm_a8w8_mxfp8_gfx950(*operands, ref, name, "32x32")
    blocker = _stall_blocker()
    blocker(*_blocker_args(), 1, 1, torch.cuda.current_stream())  # compile
    hold = cus - 8  # one free CU per XCD
    # One stream pair for the control and the real call: the blocker and the GEMM need distinct
    # hardware queues, which more streams in the process can break.
    streams = torch.cuda.Stream(), torch.cuda.Stream()

    def gemm(kernel_name, out):
        return lambda: run_gemm_a8w8_mxfp8_gfx950(*operands, out, kernel_name, "32x32")

    # Control: a GEMM whose workgroups never wait on each other. If it cannot finish either, the
    # blocker's workgroups left some XCD with no free CU on this machine (placement is up to the
    # dispatcher; MI355X nodes differ), so the wait cycle this test needs cannot be built here.
    control = "flydsl_mxpsh_96x128x128_F8_F8_B16_w4_x4_sk1"
    if _gave_up_under_blocker(
        blocker, hold, streams, gemm(control, torch.empty_like(ref))
    ):
        aiter.logger.info(
            f"decsk no-stall: skipped, a non-waiting GEMM ({control}) also waits for the "
            f"blocker with {cus - hold} CUs free (no free CU left on some XCD here)"
        )
        return
    out = nan_out(m, n)
    gave_up = _gave_up_under_blocker(
        blocker, hold, streams, gemm(name, out), warm=gemm(name, torch.empty_like(ref))
    )
    assert not gave_up, "decsk stalled until the blocker gave up"
    assert bits_equal(out, ref), name
    aiter.logger.info(f"decsk no-stall ({name}, {hold} CUs held): OK")


def _blocker_args():
    return torch.zeros(1, dtype=torch.int32), torch.zeros(2, dtype=torch.int32)


def _gave_up_under_blocker(blocker, hold, streams, call, warm=None):
    """Run ``call`` on ``streams[0]`` while ``hold`` blocker workgroups (one a CU) wait on
    ``streams[1]`` for a flag set only after it; return whether the blocker ran out of polls
    first. ``warm`` runs on the GEMM stream beforehand (decsk keeps its split counters per
    stream), outside the blocked part."""
    flag, seen = _blocker_args()
    gemm_s, block_s = streams
    gemm_s.wait_stream(torch.cuda.current_stream())
    if warm is not None:
        with torch.cuda.stream(gemm_s):
            warm()
    torch.cuda.synchronize()
    with torch.cuda.stream(block_s):
        # the GEMM's workgroups get CUs one after another: give the blocker a few seconds
        blocker(flag, seen, 20_000_000, hold, block_s)
    t0 = time.time()
    while int(seen[0].item()) < hold and time.time() - t0 < 30:
        time.sleep(0.01)
    assert int(seen[0].item()) == hold, f"blocker resident {int(seen[0])}/{hold}"
    with torch.cuda.stream(gemm_s):
        call()
        flag.fill_(1)  # releases the blocker only after the GEMM
    torch.cuda.synchronize()
    return int(seen[1].item()) != 0


DECSK_COUNTER_CASES = [
    (96, 5120, 8192, "t96x128x128_w1x4_sk2_bd2"),
    (32, 4608, 5120, "t32x128x128_w1x4_sk4_bd2"),
    (144, 512, 5120, "t48x64x128_w1x4_sk5_bd2"),  # uneven epoch shares, empty blocks
]


def test_decsk_counters(cases=DECSK_COUNTER_CASES):
    """Calls of different KS share a stream's counter set, and the 64-bit arrival words cross
    2^32 (their halves are read separately): every arrival word is set two epochs below 2^32
    and the hand-off words cleared, as in a fresh set, then four rounds of the cases in turn
    cross it, each call bitwise equal to its unseeded call. A KS that left a word off a
    multiple of DECSK_EPOCH, or a call number misread across 2^32, would let a split reduce a
    block from partials not stored yet. Runs on the current stream: ``test_decsk_no_stall``
    needs its streams on distinct hardware queues, which more streams in the process can
    break."""
    from aiter.ops.flydsl import gemm_a8w8_mxfp8_decode as decode_mod
    from aiter.ops.flydsl.kernels.mxfp8_gemm_decode import (
        DECSK_CNT_STRIDE,
        DECSK_EPOCH,
    )

    calls = decsk_ref_calls(cases, 3, "decsk counters")  # builds the stream's set
    if not calls:
        return
    cnt = decode_mod._DECSK_COUNTERS[
        (torch.cuda.current_device(), torch.cuda.current_stream().cuda_stream, None)
    ]
    # each (tile, wave) line: the arrival word (int64 at dword 0), then the hand-off words
    line = cnt.view(-1, DECSK_CNT_STRIDE)
    line.zero_()
    line[:, :2].view(torch.int64).fill_((1 << 32) - 2 * DECSK_EPOCH)
    rerun_bitwise(calls, 4)
    cnt.zero_()
    aiter.logger.info(f"decsk counters ({len(calls)} KS in turn, across 2^32): OK")


def test_decsk_handoff(cases=DECSK_COUNTER_CASES, runs=20):
    """The hand-off path, deterministically: each case's kernel built with a single look at
    the arrival word (``looks=1``), so an early split that does not find every other split
    arrived at once hands its block off, and the owner or the last arrival reduces it,
    whichever reaches the block's hand-off word second. ``runs`` calls of each case,
    every one bitwise equal to the default build (``DECSK_LOOKS`` looks)."""
    from aiter.ops.flydsl import gemm_a8w8_mxfp8_decode as decode_mod
    from aiter.ops.flydsl.kernels.mxfp8_gemm_decode import compile_mxfp8_gemm_decsk
    from aiter.ops.flydsl.kernels.tensor_shim import set_kernarg_preload

    @functools.cache
    def one_look(**kw):
        return set_kernarg_preload(compile_mxfp8_gemm_decsk(looks=1, **kw), 16)

    calls = decsk_ref_calls(cases, 4, "decsk hand-off")
    if not calls:
        return
    lazy = SimpleNamespace(lazy=one_look)
    with mock.patch.object(decode_mod, "compile_mxfp8_decsk_gemm", lazy):
        rerun_bitwise(calls, runs)
    aiter.logger.info(f"decsk hand-off (1 look, {len(calls)} cases x {runs}): OK")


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
    """One case per K-wave / decsk tile the DSv4.1 mxscale table names, at its smallest-M row
    (M, N, K, w_scale_block): every tile a row can run, at a shape it runs."""
    path = AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE_FILE
    table = pd.read_csv(path)
    table = table[
        (table["gfx"] == "gfx950")
        & table["kernelName"].str.startswith(
            ("flydsl_mxfp8_kw_", "flydsl_mxfp8_decsk_"), na=False
        )
    ].sort_values("M")
    rows = table.drop_duplicates("kernelName")
    assert len(rows), f"no K-wave / decsk row in {path}"
    return [
        (int(r.M), int(r.N), int(r.K), r.kernelName, r.w_scale_block)
        for r in rows.itertuples()
    ]


def summarize(title, rows):
    aiter.logger.info(f"{title} summary:\n{pd.DataFrame(rows).to_markdown()}")


def tuned_shapes():
    table = pd.read_csv(AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_MXFP8_BPRESHUFFLE_FILE)
    table = table[(table["gfx"] == get_gfx()) & (table["cu_num"] == get_cu_num())]
    shapes = list(table[["M", "N", "K"]].itertuples(index=False, name=None))
    if not shapes and get_gfx() == "gfx950":
        return DEFAULT_MNK_GFX950  # not tuned on this machine yet
    return shapes


# (M, N, K, kernelName after flydsl_mxfp8_128_bpreshuffle_): the fallback pick at 256
# CUs, so a catalog change that moves an untuned pick fails here.
FALLBACK_PICKS = (
    (1, 1536, 7168, "wmma_t32x32x1024_mw2_nw2_nb4_sk1_cm1_cn2"),
    (48, 6400, 7168, "wmma_t32x64x1024_mw1_nw4_nb3_sk1_cm1_cn2"),
    (333, 4096, 1536, "wmma_t64x128x512_mw1_nw4_nb3_sk1_cm2_cn4"),
    (16384, 7168, 2048, "compute_wmma_t256x256x128_mw2_nw2_nb4_sk1_cm2_cn4"),
)


def test_untuned_fallback_pick():
    """The pick for a shape without a tuned row is unfused, unsplit, at most 256 wide, of
    power-of-two geometry, fits the shape, underfills no compute tile, and is the
    pinned kernel at 256 CUs."""
    from aiter.ops import gemm_op_a8w8
    from aiter.ops.flydsl.gemm_tune.flydsl_gemm_mxfp8_128_bpreshuffle_wmma_common import (
        is_compute_kernel,
        is_pow2_geometry,
        kernel_fits_shape,
    )
    from aiter.ops.gemm_op_a8w8 import _flydsl_mxfp8_fallback_kernel as pick

    with mock.patch.object(gemm_op_a8w8, "get_cu_num", return_value=256):
        for m, n, k, name in FALLBACK_PICKS:
            got = pick.__wrapped__(m, n, k).name
            assert got == "flydsl_mxfp8_128_bpreshuffle_" + name, (m, n, k, got)

    for m, n, k in (
        (1, 1536, 7168),
        (48, 6400, 7168),
        (100, 7168, 8192),
        (333, 4096, 1536),
        (4097, 7168, 4224),
    ):
        ki = pick(m, n, k)
        assert ki is not None and kernel_fits_shape(ki, m, n, k), (m, n, k)
        assert ki.split_k == 1 and not ki.fused_splitk and ki.tile_n <= 256, ki.name
        assert is_pow2_geometry(ki), ki.name
        assert not (is_compute_kernel(ki) and m < ki.tile_m), ki.name
        # mx32 needs 32-aligned tiles and plain A; an odd M has no A-preshuffle pairing.
        k32 = pick(m, n, k, mx32=True)
        assert k32 is None or (not k32.a_preshuffle and k32.tile_n % 32 == 0), (m, n, k)
        assert pick(m | 1, n, k, a_preshuffle=True) is None


K3_TABLE = "kimik3_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv"


def test_tuner_catalog():
    """Fused split-K candidates fit by the row-stripe or the rank0 epilogue, rank0 only
    needs K % tile_k == 0, a cluster along N needs no second M tile, a partial N group
    fits only with n_tail, and the K3 table's kernelIds are the catalog's."""
    from aiter.ops.flydsl.gemm_tune import (
        flydsl_gemm_mxfp8_128_bpreshuffle_wmma_common as catalog,
    )

    assert catalog.kernels_list.keys().isdisjoint(catalog.k128_sweep_kernels)
    kernels_by_id = catalog.kernels_list | catalog.k128_sweep_kernels
    kernel = {ki.name: ki for ki in kernels_by_id.values()}
    prefix = "flydsl_mxfp8_128_bpreshuffle_wmma_"
    ki = kernel[prefix + "t16x64x256_mw1_nw4_nb4_sk5_cm1_cn1_fsk"]
    fits = lambda k: catalog.kernel_fits_shape(ki, 16, 1536, k)
    # 28 K tiles split unevenly over 5; not a tile_k multiple; one K tile per split
    assert fits(7168) and not fits(7168 + 128) and not fits(5 * 256)
    # A geometry the row-stripe epilogue fits takes it only when K tiles split evenly
    # (32 over 8), else rank0 (28 over 8).
    stripe = kernel[prefix + "t32x64x256_mw1_nw4_nb3_sk8_cm1_cn1_fsk"]
    assert catalog.kernel_fits_shape(stripe, 1, 1536, 8192)
    assert catalog.kernel_fits_shape(stripe, 1, 1536, 7168)
    n_cluster = kernel[prefix + "t16x64x128_mw1_nw4_nb4_sk6_cm1_cn2_fsk"]
    m_cluster = kernel[prefix + "t16x64x256_mw1_nw4_nb4_sk4_cm2_cn1_fsk"]
    assert catalog.kernel_fits_shape(n_cluster, 1, 7168, 4224)
    assert not catalog.kernel_fits_shape(m_cluster, 16, 7168, 4224)
    compute = prefix.replace("wmma", "compute_wmma")
    # M below the tile fits a compute kernel that clusters no M rows.
    under = kernel[compute + "t256x256x128_mw2_nw2_nb4_sk1_cm1_cn4"]
    assert catalog.kernel_fits_shape(under, 100, 12288, 7168)
    assert not catalog.kernel_fits_shape(
        kernel[compute + "t256x256x128_mw2_nw2_nb4_sk1_cm2_cn4"], 100, 12288, 7168
    )
    # A partial last group of N tiles fits a split_k=1 compute kernel for the tuner only.
    tail = kernel[compute + "t256x256x128_mw2_nw2_nb4_sk1_cm4_cn4"]
    assert catalog.kernel_fits_shape(tail, 4096, 49408, 7168, n_tail=True)
    assert not catalog.kernel_fits_shape(tail, 4096, 49408, 7168)
    assert not catalog.kernel_fits_shape(
        kernel[compute + "t256x256x128_mw2_nw2_nb4_sk2_cm2_cn2_fsk"],
        4096,
        49408,
        7168,
        n_tail=True,
    )
    # Clusters of 3 M tiles and 160-row tiles are tuner candidates the heuristics skip.
    for name in (
        compute + "t128x256x128_mw2_nw2_nb3_sk1_cm3_cn1",
        prefix + "t160x256x128_mw2_nw2_nb4_sk1_cm1_cn1",
    ):
        assert not catalog.is_pow2_geometry(kernel[name])
    table = Path(aiter.__file__).parent / "configs/model_configs" / K3_TABLE
    for row in pd.read_csv(table).query("gfx == 'gfx1250'").itertuples():
        assert kernels_by_id[row.kernelId].name == row.kernelName, row


if __name__ == "__main__":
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
    args = parser.parse_args()

    test_w_scale_layout()
    if get_gfx() not in ("gfx950", "gfx1250"):
        print(f"skip: gfx950 / gfx1250 only, got {get_gfx()}")
    else:
        shapes = args.mnk or tuned_shapes()
        if args.mnk is None and get_gfx() == "gfx950":
            shapes = shapes + RAGGED_K_MNK_GFX950
        summarize("gemm_a8w8_mxfp8_bpreshuffle", [test_gemm(*mnk) for mnk in shapes])
    if get_gfx() == "gfx1250":
        test_untuned_fallback_pick()
        test_tuner_catalog()
        test_fused_splitk_whole_row_passes()
        test_fused_splitk_large_row_stride()
        df = pd.DataFrame(
            [
                test_fused_splitk(block, name, m, n, k)
                for block, name, n, k in FUSED_SPLITK_CASES
                for m in FUSED_SPLITK_M
            ]
        )
        aiter.logger.info(f"fused split-K summary:\n{df.to_markdown(index=False)}")
        for name, n, k in MX128_DIRECT_CASES:
            for m in FUSED_SPLITK_M:
                test_mx128_kernel_direct(name, m, n, k)
        for name, n, k, ms in BOUNDED_CASES:
            for m in ms:
                test_mx128_kernel_direct(name, m, n, k)
        test_mx32_bounded_n_32x32()
    if get_gfx() == "gfx950":
        from aiter.ops.flydsl.gemm_a8w8_mxfp8_decode import (
            fits_shape,
            make_mxfp8_kwave_kernel_name,
        )

        test_bad_out_raises()
        test_decsk_graph_replay()
        test_decsk_no_stall()
        test_decsk_counters()
        test_decsk_handoff()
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
            (m, n, k, f"flydsl_mxfp8_decsk_{tile}", "1x32")
            for m, n, k, tile in DECSK_1X32_CASES_GFX950
        ]
        # a decsk row whose grid this device cannot hold at once runs the heuristic tile
        n_cases = len(cases)
        cases = [
            c
            for c in cases
            if not c[3].startswith("flydsl_mxfp8_decsk_") or decsk_fits(*c[:4])
        ]
        if len(cases) < n_cases:
            aiter.logger.info(
                f"decsk: {n_cases - len(cases)} cases skipped, grid over this device"
            )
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
        df = pd.DataFrame(rows)
        aiter.logger.info(
            f"gemm_a8w8_blockscale_bpreshuffle row-major vs pre-shuffled scales:\n"
            f"{df.to_markdown()}"
        )
        test_gemm_8wave_int64_modes()
        test_mxscale_fused_splitk_workspace_layout()
