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
shapes the launchers must reject, the split-K launchers called directly (a
split_k the Python planner never passes) and the gemm_a8w8_mxfp8_opus API.

Every OPUS regression case is labelled with the path it runs, read off a spy on
the kid launchers, and the three are checked apart:
- native OPUS on the original views: the exact family and kid, and the caller's
  XQ / WQ / scales / out reach the launcher as passed. The plain "np" kids'
  M / N / K tails are here (check_opus_native_tails), nothing copied on the host.
- OPUS with adaptation: a host copy before the kid runs. The plain API pads an
  N below 8 and the scales of a ragged K (check_opus_api_adapters); the
  bpreshuffle route packs strided inputs and writes a strided out through a
  dense temporary (check_opus_route_paths).
- FlyDSL fallback: a tuned "opus" row whose bpreshuffle kid does not run the
  shape (its alignment checks are not the plain "np" kids'), or an out that is
  not bf16 (check_opus_route_paths).
Adapted and fallback cases check the result and the caller's out separately.

On gfx950 it also runs the 8-wave kernel with preshuffled
(aiter.ops.shuffle.shuffle_scale, flattened) x/w scales over the shapes given by
-mnk_preshuffled: the result must equal the row-major-scale result bit for bit,
rows of a partial 32-row scale group included. Over -mnk_public_preshuffled it
times the public gemm_a8w8_blockscale_bpreshuffle on the same scales
row-major and pre-shuffled (scales_preshuffled=True), at the shapes whose tuned
row is the 8-wave kernel (mxscale_bpreshuffle_8wave_kernel), bitwise equal.
"""

import argparse
import contextlib
import functools
import itertools
import tempfile
import time
from types import SimpleNamespace
from unittest import mock

import pandas as pd
import pytest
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


def test_shared_gate_up():
    """Exercise both scale layouts, odd expert strides and every shared tile."""
    for scale_rows in (32, 1):
        _check_shared_gate_up(scale_rows)


def _check_shared_gate_up(scale_rows):
    from aiter import ActivationType
    from aiter.ops.flydsl import shared_expert
    from aiter.ops.flydsl.moe_common import apply_gate_up
    from aiter.ops.shuffle import shuffle_scale_n32k4

    m, h, inter = 65, 1024, 384
    device = "cuda"
    gen = torch.Generator(device=device).manual_seed(9047)

    def operand(shape):
        return torch.randint(-2, 3, shape, device=device, generator=gen).to(dtypes.fp8)

    def scales(shape):
        return torch.randint(
            124, 127, shape, device=device, dtype=torch.uint8, generator=gen
        )

    x = operand((m, h))
    xs = scales((m, h // 32))
    w = operand((2, 2 * inter, h))
    ws = scales((2, 2 * inter // scale_rows, h // 32))
    # One nonzero per output makes the down layout check exact even near zero.
    cols = torch.arange(h, device=device) % inter
    down = torch.nn.functional.one_hot(cols, inter).expand(2, -1, -1).to(dtypes.fp8)
    ds = scales((2, h // scale_rows, inter // 32))

    def pack(scale):
        return shuffle_scale_n32k4(scale).view_as(scale) if scale_rows == 1 else scale

    inputs = (
        x,
        xs,
        shuffle_weight(w, layout=(16, 16)),
        pack(ws),
        shuffle_weight(down, layout=(16, 16)),
        pack(ds),
    )
    shared = shared_expert.SharedExperts(*inputs)
    # Only row-major scales support a partial K tile at I=384.
    tk = 128 if scale_rows == 1 else 256
    from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import select_shared_spec

    down_specs = dict(shared.down_specs)
    assert select_shared_spec(down_specs, 1, 256)[2:5] == (128, 256, tk)
    assert select_shared_spec(down_specs, 2, 64)[2:5] == (64, 128, tk)
    assert select_shared_spec(down_specs, 2, 96)[2:5] == (128, 256, 128)
    assert select_shared_spec(down_specs, 4, 16)[2:5] == (32, 32, tk)
    threshold = 2 * (2 * inter // 64)
    for occupancy, tile_m, tn in [(1, 256, 256), (2, 64, 128), (2, 96, 256)]:
        regular = shared.gate_up_spec(occupancy, tile_m, threshold - 1, tokens=64)
        assert regular[3] == tn
        assert regular is shared.gate_up_spec(occupancy, tile_m, threshold, tokens=65)
        compact = shared.gate_up_spec(occupancy, tile_m, threshold, tokens=64)
        assert compact[2:5] == (64, 64, 256)
        assert compact is shared.gate_up_spec(
            occupancy, tile_m, threshold + 1, tokens=1
        )

    # Integer operands and power-of-two scales keep the fp32 dot products exact.
    a = x.float() * torch.exp2(xs.float() - 127).repeat_interleave(32, -1)

    def dequant(q, scale):
        return q.float() * torch.exp2(scale.float() - 127).repeat_interleave(
            scale_rows, -2
        ).repeat_interleave(32, -1)

    pairs = (a @ dequant(w, ws).transpose(-1, -2)).bfloat16().float()
    if scale_rows == 1:
        gate, up = pairs[..., ::2], pairs[..., 1::2]
    else:
        gate, up = pairs.chunk(2, dim=-1)
    beta, linear = 3.0, 5.0
    for act, name, limit in (
        (ActivationType.Silu, "silu", None),
        (ActivationType.Silu, "silu", 2.0),
        (ActivationType.Swiglu, "swiglu", None),
        (ActivationType.Swiglu, "swiglu", 2.0),
        (ActivationType.Situv2, "situv2", None),
    ):
        values = apply_gate_up(gate, up, name, limit, beta, linear)
        values = values.bfloat16().float().reshape(2, m, -1, 32)
        exponent = (values.abs().amax(-1).clamp_min(1e-10) / 448).log2().ceil()
        expected_scale = (exponent + 127).byte()
        expected = (
            (values / exponent.exp2().unsqueeze(-1)).to(dtypes.fp8).float().flatten(-2)
        )
        options = {
            "activation": act,
            "swiglu_limit": limit or 0.0,
            "situ_beta": beta,
            "situ_linear_beta": linear,
        }
        for tile in (
            (128, 256, 256, 3),
            (128, 256, 128, 3),
            (64, 128, 256, 3),
            (64, 128, 128, 3),
            (64, 64, 256, 4),
            (64, 64, 128, 3),
        ):
            with mock.patch.object(shared_expert, "_STANDALONE_TILE", tile):
                shared = shared_expert.SharedExperts(*inputs)
            shared.a2.view(torch.uint8).fill_(127)
            shared.a2_scale.zero_()
            with mock.patch.object(shared_expert, "gemm_a8w8_blockscale_bpreshuffle"):
                shared.forward(**options)
            assert torch.equal(shared.a2_scale, expected_scale), (act, tile)
            assert (
                checkAllclose(
                    expected,
                    shared.a2.float(),
                    rtol=0.01,
                    atol=0.01,
                    msg=f"gate/up {scale_rows=} {act} {limit=} {tile}",
                )
                < 0.001
            )
    _check_shared_gate_up_guards(shared)

    output = shared.forward()
    a2 = shared.a2.float() * torch.exp2(
        shared.a2_scale.float() - 127
    ).repeat_interleave(32, -1)
    ref = (a2 @ dequant(down, ds).transpose(-1, -2)).bfloat16()
    assert torch.equal(output, ref), scale_rows

    # Down GEMM reuses the same views and sees in-place scale updates.
    with mock.patch.object(shared_expert, "gemm_a8w8_blockscale_bpreshuffle") as down:
        shared.forward()
        shared.w2_scale[1].fill_(128)
        shared.forward(activation=ActivationType.Swiglu)
    assert down.call_count == 4
    for first, second in zip(down.call_args_list[:2], down.call_args_list[2:]):
        assert all(a is b for a, b in zip(first.args, second.args))
        assert first.kwargs["out"] is second.kwargs["out"]
    assert torch.equal(down.call_args.args[3].view(torch.uint8), shared.w2_scale[1])


def _check_shared_gate_up_guards(shared):
    """Perturb one valid launch at a time without submitting an invalid kernel."""
    from aiter import ActivationType
    from aiter.ops.flydsl import mxfp8_bpreshuffle_gemm_gfx1250 as mx

    x, w = shared.x, shared.w1[0]
    k = x.size(1)
    n = w.size(0)
    ys = shared.a2_scale[0]
    valid = {
        "XQ": x,
        "WQ": w,
        "x_scale": shared.x_scale.view(dtypes.fp8_e8m0),
        "w_scale": shared.w1_scale[0].view(dtypes.fp8_e8m0),
        "Out": shared.a2[0],
        "tile": (64, 128, 256, 3),
        "y_scale_out": ys,
    }
    misaligned = torch.empty(ys.numel() + 1, dtype=torch.uint8, device=x.device)[
        1:
    ].view_as(ys)
    for label, change in (
        ("limit", {"swiglu_limit": -1}),
        ("beta", {"activation": ActivationType.Situv2, "situ_beta": 0}),
        ("linear", {"activation": ActivationType.Situv2, "situ_linear_beta": -1}),
        ("positive", {"tile": (0, 128, 256, 3)}),
        ("tile_n", {"tile": (64, 32, 256, 3)}),
        ("n_tail", {"tile": (64, 320, 256, 3)}),
        ("k_tail", {"tile": (64, 128, 192, 3)}),
        (
            "k_group",
            {
                "XQ": x[:, :1000].contiguous(),
                "WQ": w[:, :1000].contiguous(),
                "tile": (64, 128, 200, 3),
                "x_scale": valid["x_scale"][:, :31].contiguous(),
                "w_scale": valid["w_scale"][:, :31].contiguous(),
            },
        ),
        ("buffers", {"tile": (64, 128, 256, 1)}),
        ("short_k", {"tile": (64, 128, 512, 3)}),
        ("weight", {"WQ": w[:, : k // 2].contiguous()}),
        ("output", {"Out": valid["Out"][:-1]}),
        ("scale_shape", {"y_scale_out": ys[:-1]}),
        ("scale_bytes", {"y_scale_out": ys.int()}),
        ("alignment", {"y_scale_out": misaligned}),
        ("cpu", {key: val.cpu() for key, val in valid.items() if torch.is_tensor(val)}),
        ("dtype", {"XQ": x.float()}),
        ("device", {"WQ": w.cpu()}),
        ("stride", {"WQ": torch.empty(k, n, device=x.device, dtype=w.dtype).T}),
        ("x_scale_shape", {"x_scale": valid["x_scale"][:-1]}),
        ("w_scale_shape", {"w_scale": valid["w_scale"][:-1]}),
        ("x_scale_type", {"x_scale": shared.x_scale}),
        ("w_scale_type", {"w_scale": shared.w1_scale[0]}),
    ):
        refusal = (
            RuntimeError if label.startswith(("x_scale_", "w_scale_")) else ValueError
        )
        with mock.patch.object(mx, "_run_compiled", side_effect=AssertionError(label)):
            try:
                if label in ("limit", "beta", "linear"):
                    shared.forward(**change)
                else:
                    mx.prepare_shared_gate_up_gfx1250(**(valid | change))
            except refusal:
                continue
            raise AssertionError(f"accepted invalid gate/up {label}")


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


# What a regression case runs. A case is native only when the kid's launcher is
# handed the caller's own tensors; a copy made on the host (a padded scale, a
# padded B, a dense temporary) makes it an adapted one, whatever the kernel
# handles on the device.
NATIVE = "native OPUS, original views"
ADAPTED = "OPUS with adaptation"
FALLBACK = "FlyDSL fallback"
OPUS_LAUNCHERS = {
    PLAIN: "_opus_gemm_a8w8_mxfp8_launch_raw",
    BPRESHUFFLE: "_opus_gemm_a8w8_mxfp8_bpreshuffle_launch_raw",
}
OPUS_LAUNCH_TENSORS = ("XQ", "WQ", "Y", "x_scale", "w_scale")


@contextlib.contextmanager
def opus_launch_spy():
    """Every launch of an OPUS MXFP8 kid while the block runs, as the kid's
    launcher receives it: family, kid, split_k and the five tensors (the 2D
    views of the launched operands)."""
    from aiter.ops.opus import gemm_op_a8w8 as opus_mod

    launched = []
    real = {family: getattr(opus_mod, name) for family, name in OPUS_LAUNCHERS.items()}

    def spy_of(family):
        def spy(XQ, WQ, Y, x_scale, w_scale, workspace, kid, split_k):
            launched.append(
                SimpleNamespace(
                    family=family,
                    kid=kid,
                    split_k=split_k,
                    XQ=XQ[0],
                    WQ=WQ[0],
                    Y=Y[0],
                    x_scale=x_scale,
                    w_scale=w_scale,
                )
            )
            return real[family](XQ, WQ, Y, x_scale, w_scale, workspace, kid, split_k)

        return spy

    for family, name in OPUS_LAUNCHERS.items():
        setattr(opus_mod, name, spy_of(family))
    try:
        yield launched
    finally:
        for family, name in OPUS_LAUNCHERS.items():
            setattr(opus_mod, name, real[family])


def same_view(launched, passed):
    """Whether the launcher got the caller's tensor itself: the same memory,
    shape and strides."""
    return (
        launched.data_ptr() == passed.data_ptr()
        and tuple(launched.shape) == tuple(passed.shape)
        and tuple(launched.stride()) == tuple(passed.stride())
    )


def opus_copied(launch, **passed):
    """Names of the launch tensors that are not the caller's ``passed`` ones."""
    return sorted(
        name for name, t in passed.items() if not same_view(getattr(launch, name), t)
    )


def opus_path(copied):
    return f"{ADAPTED} ({', '.join(copied)} copied)" if copied else NATIVE


def scale_padded(k):
    """Whether a launch of K needs more 1x32 scale groups than the ceil(K / 32)
    a caller passes: the zero-scale groups of the K tile pair a K that is not a
    multiple of 256 ends in (none are missing for K % 256 above 224)."""
    return -(-k // 32) < -(-k // 256) * 8


def assert_padded_scale(what, launched, scale, k):
    """A host-padded scale: ceil(K / 256) * 8 groups (and the caller's rows
    first), the caller's groups in place or behind 4 leading zero groups, and
    0x00 everywhere else."""
    sent, own = launched.view(torch.uint8), scale.view(torch.uint8)
    rows, groups = own.shape
    width = -(-k // 256) * 8 if scale_padded(k) else groups
    assert sent.shape[1] == width and sent.shape[0] >= rows, (what, sent.shape)
    leads = [
        lead
        for lead in (0, 4)
        if lead + groups <= width
        and torch.equal(sent[:rows, lead : lead + groups], own)
    ]
    assert leads, f"{what}: the caller's scale groups are not in the launched scale"
    assert int(sent.sum()) == int(own.sum()), f"{what}: padded scale groups not 0x00"
    return leads[0]


@benchmark()
def test_opus(m, n, k, family, layout, kid, split_k):
    xq, x_scale, wq, w_scale, a, b = opus_inputs(m, n, k, layout, family)
    # NaN sentinel: an element the kernel leaves unwritten fails the comparison.
    y = torch.full((m, n), float("nan"), dtype=dtypes.bf16)
    with opus_launch_spy() as launched:
        run_opus(a, b, y, x_scale, w_scale, kid, split_k, family)
    err = opus_err(xq, x_scale, wq, w_scale, y)
    # A kid launched directly reads A / B and writes C in place; only the
    # scales of a K that is not a multiple of 256 are padded on the host.
    assert len(launched) == 1 and (launched[0].family, launched[0].kid) == (
        family,
        kid,
    ), f"OPUS {family} kid {kid}: launched {[(c.family, c.kid) for c in launched]}"
    copied = opus_copied(launched[0], XQ=a, WQ=b, Y=y, x_scale=x_scale, w_scale=w_scale)
    assert copied == (
        ["w_scale", "x_scale"] if scale_padded(k) else []
    ), f"OPUS {family} kid {kid} {layout} M={m} N={n} K={k}: {copied} copied"
    del launched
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
        "path": opus_path(copied),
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


# ---- gemm_a8w8_mxfp8_bpreshuffle on a libtype "opus" tuned row ------------------
@contextlib.contextmanager
def opus_tuned_rows(rows):
    """The mxfp8 bpreshuffle tuned table replaced by libtype "opus" rows
    {(M, N, K): (kernelName, splitK)} for this device (injected, not read from
    the production CSVs). The production lookup reads them: the padded-M walk,
    the check that the row's kid runs the shape, and the FlyDSL fallback."""
    from aiter.ops import gemm_op_a8w8

    table = {
        (gemm_op_a8w8.get_gfx(), gemm_op_a8w8.get_cu_num(), m, n, k, "1x32"): {
            "libtype": "opus",
            "kernelName": name,
            "splitK": split_k,
        }
        for (m, n, k), (name, split_k) in rows.items()
    }
    real = gemm_op_a8w8._load_mxfp8_bpreshuffle_tuned
    gemm_op_a8w8._load_mxfp8_bpreshuffle_tuned = lambda tuned_file: table
    gemm_op_a8w8._get_mxfp8_bpreshuffle_config.cache_clear()
    try:
        yield
    finally:
        gemm_op_a8w8._load_mxfp8_bpreshuffle_tuned = real
        gemm_op_a8w8._get_mxfp8_bpreshuffle_config.cache_clear()


@benchmark()
def test_opus_route(m, n, k, kid, split_k):
    """gemm_a8w8_mxfp8_bpreshuffle on a libtype "opus" row of dense operands and
    a K that is a multiple of 256: native OPUS, that a8w8_mxfp8_bpreshuffle kid
    on the caller's own tensors."""
    name = opus_registry(BPRESHUFFLE)[kid].name
    xq, x_scale, wq, w_scale, _, b = opus_inputs(m, n, k, "NT", BPRESHUFFLE)
    out = torch.full((m, n), float("nan"), dtype=dtypes.bf16)
    with opus_tuned_rows({(m, n, k): (name, split_k)}):
        with opus_launch_spy() as launched:
            got = aiter.gemm_a8w8_mxfp8_bpreshuffle(xq, b, x_scale, w_scale, out=out)
        _, us = run_gemm(xq, b, x_scale, w_scale)
    assert [(c.family, c.kid, c.split_k) for c in launched] == [
        (BPRESHUFFLE, kid, split_k)
    ], f"public route to {name}: launched {[(c.family, c.kid) for c in launched]}"
    copied = opus_copied(
        launched[0], XQ=xq, WQ=b, Y=out, x_scale=x_scale, w_scale=w_scale
    )
    assert got is out and not copied, f"public route to {name}: {copied} copied"
    err = opus_err(xq, x_scale, wq, w_scale, out)
    assert err == 0, f"public route to {name}: err {err}"
    return {"kernel": name, "path": NATIVE, "us": round(us, 2), "err": err}


def check_opus_route_paths():
    """gemm_a8w8_mxfp8_bpreshuffle on libtype "opus" rows, one labelled case per
    path of the route:

    - native OPUS: dense operands, a K that is a multiple of 256 and a bf16
      out. The row's kid, in the bpreshuffle family, on the caller's XQ / WQ /
      scales / out.
    - OPUS with adaptation: the row's kid, behind a copy the route makes. A
      strided XQ / WQ or scale is packed, a strided out is written through a dense
      temporary, and the scales of a K that is not a multiple of 256 are
      padded with zeroed groups. Everything else still reaches the launcher as
      passed.
    - FlyDSL fallback: no OPUS launch. The bpreshuffle kids are not the plain
      "np" ones: they need K % 32 == 0 and N % 16 == 0 (which the 16x16 weight
      shuffle implies), a split-K kid K % (S * 256) == 0, and all write bf16.
      A row whose kid does not run the shape, or an out of another dtype,
      runs the FlyDSL heuristic instead.

    The result and the caller's out are checked separately: the returned
    tensor against the reference, then the caller's buffer (the same object
    when it was passed, its elements, and the memory around it untouched)."""
    from aiter.ops import gemm_op_a8w8
    from aiter.ops.flydsl import batched_gemm_a8w8 as bmm_mod
    from aiter.ops.flydsl import gemm_a8w8_mxfp8 as mxpsh_mod

    kids = opus_registry(BPRESHUFFLE)
    np_kid, inst = next((k, i) for k, i in kids.items() if i.co_variant == "np")
    sk_kid, sk = next((k, i) for k, i in kids.items() if i.co_variant == "sk")
    n, tiles_m = 3 * inst.B_N, 2 * inst.B_M
    ragged_m = tiles_m - 3
    padded_m = gemm_op_a8w8.get_padded_m(ragged_m, n, 768, 0)
    assert padded_m != ragged_m, "the ragged M must be served by a padded-M row"
    np_row, sk_row = (inst.name, 1), (sk.name, 2)
    # (case, M, K, M of the tuned row, row, variant, expected): expected is the
    # (kid, launch tensors copied) of an OPUS case, or the FlyDSL entry of a
    # fallback.
    cases = [
        ("dense operands", tiles_m, 768, tiles_m, np_row, None, (np_kid, [])),
        ("no out", tiles_m, 768, tiles_m, np_row, "no out", (np_kid, [])),
        ("ragged M, padded-M row", ragged_m, 768, padded_m, np_row, None, (np_kid, [])),
        ("split-K row", tiles_m, 1024, tiles_m, sk_row, None, (sk_kid, [])),
        ("strided out", tiles_m, 768, tiles_m, np_row, "out", (np_kid, ["Y"])),
        ("strided XQ", tiles_m, 768, tiles_m, np_row, "XQ", (np_kid, ["XQ"])),
        ("strided WQ", tiles_m, 768, tiles_m, np_row, "WQ", (np_kid, ["WQ"])),
        (
            "strided scales",
            tiles_m,
            768,
            tiles_m,
            np_row,
            "scales",
            (np_kid, ["w_scale", "x_scale"]),
        ),
        (
            "K % 256 != 0",
            tiles_m,
            288,
            tiles_m,
            np_row,
            None,
            (np_kid, ["w_scale", "x_scale"]),
        ),
        ("split-K row, K % 512 != 0", tiles_m, 768, tiles_m, sk_row, None, "mxpsh"),
        ("split-K row, K % 128 != 0", tiles_m, 288, tiles_m, sk_row, None, "bmm"),
        ("fp16 out", tiles_m, 768, tiles_m, np_row, "fp16", "mxpsh"),
    ]
    rows = []
    for case, m, k, row_m, row, variant, expected in cases:
        xq, x_scale, wq, w_scale, _, b = opus_inputs(m, n, k, "NT", BPRESHUFFLE)
        a = xq
        if variant == "XQ":
            a = torch.empty(m, k + 64, dtype=xq.dtype)[:, :k]
            a.copy_(xq)
        if variant == "WQ":
            shuffled, b = b, torch.empty(n, k + 64, dtype=b.dtype)[:, :k]
            b.copy_(shuffled)
        if variant == "scales":
            # Keep the 1x32 shapes but leave a gap after every row. K needs no
            # padding, so only the production route can make the scales dense.
            x_scale = x_scale.new_empty(m, k // 32 + 1)[:, :-1].copy_(x_scale)
            w_scale = w_scale.new_empty(n, k // 32 + 1)[:, :-1].copy_(w_scale)
            assert not x_scale.is_contiguous() and not w_scale.is_contiguous()
        # NaN sentinel around the caller's buffer: one row past M, and for a
        # strided out the gap past N of every row.
        dtype = dtypes.fp16 if variant == "fp16" else dtypes.bf16
        gap = 16 if variant == "out" else 0
        base = torch.full((m + 1, n + gap), float("nan"), dtype=dtype)
        out = None if variant == "no out" else base[:m, :n]
        with opus_tuned_rows(
            {(row_m, n, k): row}
        ), opus_launch_spy() as launched, mock.patch.object(
            mxpsh_mod, "run_gemm_a8w8_mxfp8", wraps=mxpsh_mod.run_gemm_a8w8_mxfp8
        ) as mxpsh, mock.patch.object(
            bmm_mod, "run_bmm_a8w8_mxfp8", wraps=bmm_mod.run_bmm_a8w8_mxfp8
        ) as bmm:
            got = aiter.gemm_a8w8_mxfp8_bpreshuffle(a, b, x_scale, w_scale, out=out)
        flydsl = [name for name, f in (("mxpsh", mxpsh), ("bmm", bmm)) if f.call_count]
        if isinstance(expected, str):
            assert not launched, f"{case}: launched OPUS kid {launched[0].kid}"
            assert flydsl == [expected], f"{case}: FlyDSL ran {flydsl}"
            path, kid = f"{FALLBACK} ({expected})", None
        else:
            kid, want_copied = expected
            assert not flydsl, f"{case}: FlyDSL ran {flydsl}"
            assert [(c.family, c.kid) for c in launched] == [
                (BPRESHUFFLE, kid)
            ], f"{case}: launched {[(c.family, c.kid) for c in launched]}"
            copied = opus_copied(
                launched[0], XQ=a, WQ=b, Y=got, x_scale=x_scale, w_scale=w_scale
            )
            assert copied == want_copied, f"{case}: {copied} copied"
            for name in ("x_scale", "w_scale"):
                if name in copied:
                    assert_padded_scale(
                        f"{case} {name}",
                        getattr(launched[0], name),
                        {"x_scale": x_scale, "w_scale": w_scale}[name],
                        k,
                    )
            path = opus_path(copied)
        # The result ...
        err = opus_err(xq, x_scale, wq, w_scale, got)
        assert err == 0, f"{case}: result err {err}"
        assert tuple(got.shape) == (m, n) and got.dtype == dtype, case
        # ... and the caller's buffer.
        if out is not None:
            assert got is out, f"{case}: the result is not the caller's out"
            out_err = opus_err(xq, x_scale, wq, w_scale, base[:m, :n])
            assert out_err == 0, f"{case}: out err {out_err}"
            assert bool(base[m:].isnan().all()) and bool(
                base[:m, n:].isnan().all()
            ), f"{case}: wrote outside out"
        rows.append(
            {
                "case": case,
                "M": m,
                "N": n,
                "K": k,
                "row": f"{row[0].split('_co_')[1]} M={row_m} S={row[1]}",
                "path": path,
                "kid": kid,
                "err": err,
            }
        )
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
    bp_kid = next(
        i for i, k in opus_registry(BPRESHUFFLE).items() if k.co_variant == "np"
    )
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
        "K not a multiple of split_k * 256": (xq, b, x_scale, w_scale, PLAIN, sk, 2),
        "bpreshuffle with B stored [K, N]": (
            a_nn,
            b_nn,
            x_scale,
            w_scale,
            BPRESHUFFLE,
            bp_kid,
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
        except (RuntimeError, ValueError) as e:
            if family == BPRESHUFFLE:
                assert "takes K-contiguous XQ / WQ only (NT)" in str(e), str(e)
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
    # The scales and each tile fit, but the total tile count exceeds int32.
    grid = not a8w8_mxfp8_kid_runs(kids[np_kid], (1 << 28) - 1, 1 << 20, 256)
    assert grid, "tile count past int32 accepted"
    rows.append({"case": "tiles > INT32_MAX", "kid": np_kid, "rejected": grid})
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


def opus_raw_launch(family, a, b, y, x_scale, w_scale, workspace, kid, split_k):
    """A kid's launcher called directly, as a caller that skips the Python
    planner reaches it: split_k and the workspace go in as given. Returns the
    launcher's refusal, or None when it launched."""
    from aiter.ops.opus import gemm_op_a8w8 as opus_mod

    launch = getattr(opus_mod, OPUS_LAUNCHERS[family])
    a, b, y = (t if t.dim() == 3 else t[None] for t in (a, b, y))  # 3D: a batch
    try:
        launch(a, b, y, x_scale, w_scale, workspace, kid, split_k)
        torch.cuda.synchronize()
    except RuntimeError as e:
        return str(e)
    return None


# split_k whose product with 256 leaves int32. Wrapped, 2^23 * 256 is INT32_MIN
# and 2^24 * 256 is 0 (a K % 0 in the launcher); (2^24 + 1) * 256 is 256 and
# (2^31 - 1) * 256 is -256, which both divide every K the split-K kids take.
OPUS_SPLIT_K_PAST_INT32 = {
    "2^23": 1 << 23,
    "2^24": 1 << 24,
    "2^24 + 1": (1 << 24) + 1,
    "2^31 - 1": (1 << 31) - 1,
}


def check_opus_raw_split_k():
    """split_k and the workspace as every split-K kid's launcher checks them,
    both families, on direct calls: run_opus plans both (and would allocate
    split_k segments of workspace before the launcher sees split_k).

    - K / 256 segments, one K tile pair each and the most a K splits into, run.
    - One segment more is refused, and so is a split_k whose product with 256
      leaves int32: on split_k against K / 256, before anything multiplies by it.
    - Then a split_k that does not divide K / 256, a missing workspace, and a
      workspace of 4 GiB.
    A refused call launches nothing: Y and the workspace, NaN before it, are
    still NaN. The planner (a8w8_mxfp8_kid_runs) agrees on every split_k."""
    from aiter.ops.opus.gemm_op_a8w8 import a8w8_mxfp8_kid_runs

    over = "exceeds K / 256"
    small = (16, 128)
    # (case, (M, N, K), split_k, workspace segments (None: no workspace),
    #  the launcher's refusal (None: it runs))
    cases = [
        ("K / 256 segments", (*small, k), k // 256, k // 256, None) for k in (256, 512)
    ]
    cases += [
        ("one segment over K / 256", (*small, k), k // 256 + 1, 1, over)
        for k in (256, 512)
    ]
    cases += [
        (f"split_k = {name}", (*small, 256), split_k, 1, over)
        for name, split_k in OPUS_SPLIT_K_PAST_INT32.items()
    ]
    cases += [
        (
            "split_k does not divide K / 256",
            (*small, 768),
            2,
            2,
            "is not a multiple of splitK * 256",
        ),
        ("no workspace", (*small, 512), 2, None, "requires a workspace"),
        ("workspace of 4 GiB", (4096, 4096, 16384), 64, 1, "exceeds 4 GiB"),
    ]
    sk_kids = [
        (family, kid, inst)
        for family in (PLAIN, BPRESHUFFLE)
        for kid, inst in sorted(opus_registry(family).items())
        if inst.co_variant == "sk"
    ]
    assert {family for family, _, _ in sk_kids} == {PLAIN, BPRESHUFFLE}
    rows = []
    for case, (m, n, k), split_k, segments, refusal in cases:
        inputs = {
            family: opus_inputs(m, n, k, "NT", family)
            for family in (PLAIN, BPRESHUFFLE)
        }
        for family, kid, inst in sk_kids:
            what = f"{inst.name} M={m} N={n} K={k} split_k={split_k} ({case})"
            xq, x_scale, wq, w_scale, a, b = inputs[family]
            segment = (-(-m // inst.B_M) * inst.B_M) * (-(-n // inst.B_N) * inst.B_N)
            y = torch.full((m, n), float("nan"), dtype=dtypes.bf16)
            work = None
            if segments is not None:
                work = torch.full(
                    (segments * segment,), float("nan"), dtype=torch.float32
                )
                runs = a8w8_mxfp8_kid_runs(inst, m, n, k, split_k)
                assert runs == (refusal is None), f"{what}: planner says {runs}"
            got = opus_raw_launch(family, a, b, y, x_scale, w_scale, work, kid, split_k)
            if refusal is None:
                assert got is None, f"{what} refused: {got}"
                err = opus_err(xq, x_scale, wq, w_scale, y)
                assert err == 0, f"{what}: err {err}"
                continue
            assert got is not None and refusal in got, f"{what} not refused: {got}"
            written = [
                name
                for name, t in (("Y", y), ("workspace", work))
                if t is not None and not bool(t.isnan().all())
            ]
            assert not written, f"{what}: refused, but {written} was written"
        rows.append(
            {
                "case": case,
                "M": m,
                "N": n,
                "K": k,
                "split_k": split_k,
                "workspace": "none" if segments is None else f"{segments} segment(s)",
                "kids": len(sk_kids),
                "launcher": (
                    "runs, err 0"
                    if refusal is None
                    else f"refuses ({refusal}), nothing launched"
                ),
            }
        )
    return rows


def check_opus_launch_contract():
    """Logical versus raw scales, write ranges and void dispatch for both families."""
    from aiter.ops.opus import gemm_a8w8_mxfp8_opus

    rows = []
    m = n = 16
    y = torch.empty(m, n, dtype=dtypes.bf16)
    public = aiter.gemm_a8w8_mxfp8_bpreshuffle
    for family, name in OPUS_LAUNCHERS.items():
        raw = getattr(torch.ops.aiter, name).default
        writes = {
            a.name
            for a in raw._schema.arguments
            if a.alias_info and a.alias_info.is_write
        }
        assert writes == {"Y", "workspace"} and not raw._schema.returns
        kids = opus_registry(family)
        kid = next(i for i, inst in kids.items() if inst.co_variant == "np")
        sk = next(i for i, inst in kids.items() if inst.co_variant == "sk")
        for k, launch, split in ((65, kid, 0), (256, kid, 0), (512, sk, 2)):
            # Ones are their own weight shuffle. Read/read aliases are valid.
            a = torch.ones(m, k).to(dtypes.fp8)
            s = torch.full((m, -(-k // 32)), 127, dtype=torch.uint8)
            padded = torch.nn.functional.pad(s, (4, 1))
            with mock.patch.object(
                torch, "empty", side_effect=AssertionError("allocated workspace")
            ):
                for bad in (s[:, :-1].contiguous(), s[:-1], padded):
                    for xs, ws in ((bad, s), (s, bad)):
                        with pytest.raises(
                            ValueError, match="x_scale / w_scale must be"
                        ):
                            run_opus(a, a, y, xs, ws, launch, split, family)
            if k == 65 and family == BPRESHUFFLE:
                continue  # Only plain can run a partial 1x32 group.
            assert run_opus(a, a, y, s, s, launch, split, family) is y
            assert bool((y == k).all())
            if k == 65:
                # The raw NT image takes four leading zero groups.
                y.zero_()
                assert (
                    raw(a[None], a[None], y[None], padded, padded, None, kid, 0) is None
                )
                assert bool((y == k).all())
                with pytest.raises(ValueError, match="Y must not overlap x_scale"):
                    run_opus(a, a, y, y.view(torch.uint8)[:, :3], s, kid, 0)
            rows.append({"family": family, "K": k, "kid": launch, "ok": True})

        # K=512: N=0 must never reach a zero grid. Only production returns out.
        empty = y[:, :0]
        with pytest.raises(ValueError, match="M, N, K > 0"):
            run_opus(a, a[:0], empty, s, s[:0], kid, 0, family)
        with pytest.raises(RuntimeError, match="must be positive"):
            raw(a[None], a[None, :0], empty[None], s, s[:0], None, kid, 0)
        args = (a[None], a.clone()[None], y[None], s, s.clone(), None, kid, 0)
        torch.library.opcheck(raw, args, test_utils=("test_faketensor",))

        # Overlap each input with either write, at unequal addresses.
        used = 2 * kids[sk].B_M * kids[sk].B_N
        work = torch.zeros(used + m * n, dtype=torch.float32)
        data = work.view(torch.uint8)
        out = data[: y.nbytes].view(y.dtype).view_as(y)
        for i, label in enumerate(("XQ", "WQ", "x_scale", "w_scale")):
            inputs = [a, a, s, s]
            t = inputs[i]
            if family == PLAIN and i < 2:
                t = t.T.contiguous().T  # dense transposed
            inputs[i] = data[32:].view(t.dtype).as_strided(t.shape, t.stride())
            x, w, xs, ws = inputs
            with pytest.raises(RuntimeError, match=f"Y must not overlap {label}"):
                run_opus(x, w, out, xs, ws, kid, 0, family)
            with pytest.raises(
                RuntimeError, match=f"workspace must not overlap {label}"
            ):
                raw(x[None], w[None], y[None], xs, ws, work, sk, 2)
        assert not work.count_nonzero()
        # One row inside the writable prefix, then adjacent in the same storage.
        out = work.view(y.dtype)[2 * used - n :].view(-1, n)
        with pytest.raises(RuntimeError, match="workspace must not overlap Y"):
            raw(a[None], a[None], out[None, :m], s, s, work, sk, 2)
        raw(a[None], a[None], out[None, 1 : m + 1], s, s, work, sk, 2)
        assert bool((out[1 : m + 1] == k).all())

        # Neither packing inputs nor copying back from a temporary may hide aliases.
        b = a.clone()
        if family == PLAIN:
            with pytest.raises(ValueError, match="Y must not overlap WQ"):
                gemm_a8w8_mxfp8_opus(a, b[:5], s, s[:5], out=b.view(y.dtype)[:, :5])
        else:
            assert public(a, b[:0], s, s[:0], out=empty) is empty
            with opus_tuned_rows({(m, n, k): (kids[kid].name, 1)}):
                with pytest.raises(ValueError, match="Y must not overlap XQ"):
                    public(a, b, s, s, out=a.view(y.dtype)[:, :n])
                with pytest.raises(ValueError, match="Y must not overlap w_scale"):
                    public(a, b, s, y.view(torch.uint8)[:, :n], out=y)
    return rows


def check_opus_raw_entry():
    """The entry points called directly on what the Python wrappers never pass,
    an "np" kid of both families: an int8 scale (one byte, but not e8m0) is
    refused, and so is a batch past the 65536 that grid.z holds
    (hipDeviceProp_t::maxGridSize), which itself runs. A refused call launches
    nothing: Y, NaN before it, is still NaN."""
    rows = []
    limit, m, n, k = 65536, 1, 16, 256
    for family in (PLAIN, BPRESHUFFLE):
        kid, inst = next(
            (kid, inst)
            for kid, inst in sorted(opus_registry(family).items())
            if inst.co_variant == "np"
        )
        for case, batch, int8, refusal in (
            ("int8 x_scale", 1, 0, "x_scale must be e8m0 or uint8"),
            ("int8 w_scale", 1, 1, "w_scale must be e8m0 or uint8"),
            (f"batch {limit}", limit, None, None),
            (f"batch {limit + 1}", limit + 1, None, f"needs batch <= {limit}"),
        ):
            # A differs per batch; B is all ones (its own weight shuffle) and
            # the scales are 2^0: every Y[b, 0, :] is the sum of A[b, 0, :].
            a = (torch.randint(-4, 5, (batch, m, k)) / 4).to(dtypes.fp8)
            b = torch.ones(1, 1, 1).to(dtypes.fp8).expand(batch, n, k).contiguous()
            scales = [
                torch.full((batch * r, k // 32), 127, dtype=torch.uint8) for r in (m, n)
            ]
            if int8 is not None:
                scales[int8] = scales[int8].view(torch.int8)
            y = torch.full((batch, m, n), float("nan"), dtype=dtypes.bf16)
            got = opus_raw_launch(family, a, b, y, *scales, None, kid, 0)
            what = f"{inst.name} called directly, {case}"
            if refusal is None:
                ref = a.float().sum(-1, keepdim=True).to(dtypes.bf16)
                assert got is None and bool((y == ref).all()), f"{what}: {got}"
            else:
                assert got is not None and refusal in got, f"{what} not refused: {got}"
                assert bool(y.isnan().all()), f"{what}: refused, but Y was written"
            rows.append(
                {"kernel": inst.name, "case": case, "refused": refusal is not None}
            )
    return rows


# ---- gemm_a8w8_mxfp8_opus (plain NT / NN / TT / TN) ----------------------------
def opus_api_inputs(m, n, k, layout):
    """Plain operands of any K as ``layout`` stores them, their row-major
    [rows, ceil(K / 32)] scales (the last group over the K % 32 elements left)
    and the fp32 reference."""

    def quant(rows):
        x = torch.zeros(rows, -(-k // 32) * 32, dtype=dtypes.bf16)
        x[:, :k] = torch.randn(rows, k, dtype=dtypes.bf16)
        return per_group_quant_hip(
            x, quant_dtype=dtypes.fp8, group_size=32, scale_type=dtypes.fp8_e8m0
        )

    (xq, x_scale), (wq, w_scale) = quant(m), quant(n)
    ref = run_torch(xq, x_scale, wq, w_scale, (1, 32))
    a, b = xq[:, :k].contiguous(), wq[:, :k].contiguous()
    return (
        ref,
        a if layout[0] == "N" else a.T.contiguous().T,
        b if layout[1] == "T" else b.T.contiguous().T,
        x_scale,
        w_scale,
    )


def opus_api_case(m, n, k, layout, kid=None, with_out=True):
    """One gemm_a8w8_mxfp8_opus call under the launch spy.

    Checks the result against the reference and, separately, the caller's
    buffers: ``out`` is the returned tensor, holds the result and nothing past
    its M rows is written (NaN sentinel), and the inputs are left as passed.
    Checks the family and the kid launched (``kid``, or the one picked by
    shape) and what a host-padded launch tensor holds. Returns (the launch,
    names of the launch tensors that are not the caller's)."""
    from aiter.ops.opus import gemm_a8w8_mxfp8_opus
    from aiter.ops.opus.gemm_op_a8w8 import _mxfp8_direction, _select_a8w8_mxfp8_kid

    what = f"API {layout} M={m} N={n} K={k} kid={kid} out={with_out}"
    ref, a, b, x_scale, w_scale = opus_api_inputs(m, n, k, layout)
    inputs = {"XQ": a, "WQ": b, "x_scale": x_scale, "w_scale": w_scale}
    passed = {name: t.view(torch.uint8).clone() for name, t in inputs.items()}
    base = torch.full((m + 1, n), float("nan"), dtype=dtypes.bf16)
    out = base[:m] if with_out else None
    with opus_launch_spy() as launched:
        got = gemm_a8w8_mxfp8_opus(a, b, x_scale, w_scale, kernelId=kid, out=out)
    # The result ...
    assert tuple(got.shape) == (m, n) and got.is_contiguous(), what
    err = checkAllclose(ref, got.float(), printLog=False)
    assert err == 0, f"{what}: result err {err}"
    # ... and the caller's buffers.
    if with_out:
        assert got is out, f"{what}: the result is not the caller's out"
        out_err = checkAllclose(ref, base[:m].float(), printLog=False)
        assert out_err == 0, f"{what}: out err {out_err}"
        assert bool(base[m:].isnan().all()), f"{what}: wrote past out"
    for name, t in inputs.items():
        assert torch.equal(t.view(torch.uint8), passed[name]), f"{what}: {name} changed"
    # What was launched.
    assert len(launched) == 1, f"{what}: {len(launched)} launches"
    launch = launched[0]
    if kid is None:
        kid = _select_a8w8_mxfp8_kid(
            _mxfp8_direction(a, b), m, max(n, 8), k, get_gfx(), get_cu_num()
        )
    assert (launch.family, launch.kid) == (
        PLAIN,
        kid,
    ), f"{what}: launched {launch.family} kid {launch.kid}"
    copied = opus_copied(launch, Y=got, **inputs)
    if "WQ" in copied:  # B below 8 rows, zero-padded to 8
        sent = launch.WQ.view(torch.uint8)
        assert tuple(sent.shape) == (8, k) and torch.equal(
            sent[:n], passed["WQ"]
        ), f"{what}: padded B"
        assert not bool(sent[n:].any()), f"{what}: padded B rows not zero"
        assert tuple(launch.Y.shape) == (m, 8), f"{what}: padded C"
    for name in ("x_scale", "w_scale"):
        if name in copied:
            assert_padded_scale(
                f"{what} {name}", getattr(launch, name), inputs[name], k
            )
    return launch, copied


@benchmark()
def test_opus_api(m, n, k, layout):
    """gemm_a8w8_mxfp8_opus on plain NT / NN / TT / TN storage, kid picked by shape."""
    from aiter.ops.opus import gemm_a8w8_mxfp8_opus

    xq, x_scale, wq, w_scale, a, b = opus_inputs(m, n, k, layout)
    with opus_launch_spy() as launched:
        y = gemm_a8w8_mxfp8_opus(a, b, x_scale, w_scale)
    err = opus_err(xq, x_scale, wq, w_scale, y)
    assert err == 0, f"API {layout} M={m} N={n} K={k}: err {err}"
    assert len(launched) == 1 and launched[0].family == PLAIN, f"API {layout}"
    copied = opus_copied(launched[0], XQ=a, WQ=b, Y=y, x_scale=x_scale, w_scale=w_scale)
    kid = launched[0].kid
    del launched
    _, us = run_perftest(gemm_a8w8_mxfp8_opus, a, b, x_scale, w_scale)
    return {
        "kernel": opus_registry()[kid].name,
        "path": opus_path(copied),
        "us": round(us, 2),
        "err": err,
    }


def check_opus_native_tails():
    """The plain "np" kids' own M / N / K tails, on every "np" kid and layout:
    native OPUS on the original views. Nothing is copied on the host, so the
    kernel alone handles the tail: the overlapped last M / N tile of a matrix
    of a tile or more, a matrix below one tile that 16 does not divide (the
    chunk at M / N of an operand stored [K, M] / [K, N]), N = 8 and 9 (the
    smallest C stores), one row, and a K that 32 does not divide (the chunks
    at K of a row-major operand). The K tails are at K % 256 above 224, where
    ceil(K / 32) groups are already every group the launch reads; any other
    ragged K also pads the scales on the host (check_opus_api_adapters).

    Each case asserts the family, the kid, and that XQ, WQ, both scales and
    the caller's out reach the kid's launcher as passed."""
    rows = []
    for kid, inst in opus_registry().items():
        if inst.co_variant != "np":
            continue
        B_M, B_N = inst.B_M, inst.B_N
        cases = {
            "tile-aligned": (2 * B_M, 2 * B_N, 512),
            "M tail (overlapped tile)": (B_M + 7, 2 * B_N, 512),
            "N tail (overlapped tile)": (2 * B_M, B_N + 9, 512),
            "M and N tails": (B_M + 1, 2 * B_N + 1, 256),
            "below one tile": (B_M - 27, B_N - 7, 512),
            "N = 8": (B_M + 7, 8, 256),
            "N = 9": (B_M - 27, 9, 256),
            "one row": (1, B_N + 9, 512),
            "K tail": (2 * B_M, 2 * B_N, 250),
            "K tail, M and N tails": (B_M + 7, B_N + 9, 1017),
            "K tail, below one tile": (B_M - 27, B_N - 7, 250),
        }
        for case, (m, n, k) in cases.items():
            for layout in OPUS_LAYOUTS:
                _, copied = opus_api_case(m, n, k, layout, kid)
                assert not copied, f"kid {kid} {layout} {case}: {copied} copied"
            rows.append(
                {
                    "case": case,
                    "kernel": inst.name,
                    "M": m,
                    "N": n,
                    "K": k,
                    "layouts": " ".join(OPUS_LAYOUTS),
                    "path": NATIVE,
                    "kid": kid,
                    "err": 0,
                }
            )
    return rows


def check_opus_api_adapters():
    """What gemm_a8w8_mxfp8_opus copies on the host before a plain "np" kid
    runs, every layout: OPUS with adaptation.

    - N below 8: B and its scale are zero-padded to 8 rows and C is written to
      a [M, 8] temporary. With and without the caller's out.
    - a K that is not a multiple of 256 (K % 256 up to 224): both scales are
      padded with zeroed 1x32 groups. A mixed path: XQ, WQ and out still reach
      the launcher as passed, and for K % 32 != 0 the kernel rewrites the
      chunks at K itself. On every "np" kid: an even and an odd number of K
      tiles (the odd one runs its zero-scale tile first), K % 32 == 0 and not.
    - both at once."""
    kids = opus_registry()
    np_kids = [kid for kid, inst in kids.items() if inst.co_variant == "np"]
    narrow, scales = ["WQ", "Y", "w_scale"], ["w_scale", "x_scale"]
    # (case, (M, N, K), kids, with and / or without out, launch tensors copied)
    cases = [
        ("N below 8", (300, 5, 512), [None], (True, False), narrow),
        ("N below 8", (17, 7, 256), [None], (True, False), narrow),
        ("N = 1", (300, 1, 512), [None], (True, False), narrow),
        # K % 256 above 224: the kernel's K tail on unpadded scales.
        ("N below 8, K tail", (100, 5, 250), [None], (True, False), narrow),
        ("K % 256 != 0", (300, 419, 288), np_kids, (True,), scales),
        ("K % 256 != 0", (300, 419, 96), np_kids, (True,), scales),
        ("K % 32 != 0, even K tiles", (300, 419, 900), np_kids, (True,), scales),
        ("K % 32 != 0, odd K tiles", (300, 419, 289), np_kids, (True,), scales),
        ("K % 32 != 0, below one tile", (100, 121, 1025), np_kids, (True,), scales),
        (
            "N below 8, K % 256 != 0",
            (100, 5, 384),
            [None],
            (True, False),
            ["WQ", "Y", "w_scale", "x_scale"],
        ),
        (
            "N = 1, K % 32 != 0",
            (40, 1, 257),
            [None],
            (True, False),
            ["WQ", "Y", "w_scale", "x_scale"],
        ),
    ]
    rows = []
    for case, (m, n, k), case_kids, outs, want in cases:
        launched = set()
        for kid, layout, with_out in itertools.product(case_kids, OPUS_LAYOUTS, outs):
            launch, copied = opus_api_case(m, n, k, layout, kid, with_out)
            assert copied == want, f"{case} {layout} kid {kid}: {copied} copied"
            launched.add(launch.kid)
        rows.append(
            {
                "case": case,
                "M": m,
                "N": n,
                "K": k,
                "layouts": " ".join(OPUS_LAYOUTS),
                "out": " / ".join("passed" if o else "none" for o in outs),
                "path": opus_path(want),
                "kids": len(launched),
                "err": 0,
            }
        )
    return rows


def check_opus_api():
    """gemm_a8w8_mxfp8_opus: an explicit split-K kernelId into the caller's
    out, any positive M / N / K with the kid picked by shape (each row
    labelled with the path it ran), and unsupported storage and scale shapes
    rejected."""
    from aiter.ops.opus import gemm_a8w8_mxfp8_opus

    kids = opus_registry()
    sk = next(kid for kid, inst in kids.items() if inst.co_variant == "sk")
    rows = []
    # A split-K kid by kernelId (it picks its split) into the caller's buffer.
    xq, x_scale, wq, w_scale, a, b = opus_inputs(304, 416, 1024, "TN")
    out = torch.full((304, 416), float("nan"), dtype=dtypes.bf16)
    with opus_launch_spy() as launched:
        y = gemm_a8w8_mxfp8_opus(a, b, x_scale, w_scale, kernelId=sk, out=out)
    err = opus_err(xq, x_scale, wq, w_scale, out)
    assert y is out and err == 0, f"kernelId {sk} + out: err {err}"
    assert [(c.family, c.kid) for c in launched] == [(PLAIN, sk)], "kernelId (split-K)"
    copied = opus_copied(
        launched[0], XQ=a, WQ=b, Y=out, x_scale=x_scale, w_scale=w_scale
    )
    assert not copied, f"kernelId {sk} + out: {copied} copied"
    rows.append(
        {"case": "kernelId (split-K) + out", "path": NATIVE, "kid": sk, "ok": True}
    )
    # Any M / N / K on every plain layout, the kid picked by shape: overlapped
    # last tiles (M, N of a tile or more), a matrix below a tile, an N below 8,
    # a K that is a multiple of 32, of 16 or of neither, and one below 16.
    for m, n, k in (
        (17, 17, 17),
        (24, 40, 40),
        (312, 416, 768),
        (1023, 1023, 1023),
        (300, 1000, 288),
        (257, 130, 1040),
        (304, 416, 1025),
        (1029, 77, 48),
        (100, 5, 384),
        (9, 121, 128),
        # One row: the same memory stored [1, K] or [K, 1], run row-major.
        (1, 40, 129),
        (40, 1, 257),
        (1, 1, 1025),
    ):
        want = sorted(
            ({"WQ", "Y", "w_scale"} if n < 8 else set())
            | ({"x_scale", "w_scale"} if scale_padded(k) else set())
        )
        for layout in OPUS_LAYOUTS:
            launch, copied = opus_api_case(m, n, k, layout, with_out=n == 77)
            assert copied == want, f"API {layout} M={m} N={n} K={k}: {copied} copied"
            rows.append(
                {
                    "case": f"M={m} N={n} K={k} {layout}",
                    "path": opus_path(copied),
                    "kid": launch.kid,
                    "ok": True,
                }
            )
    k = 1025
    _, a_k, b_k, x_scale_k, w_scale_k = opus_api_inputs(304, 416, k, "NT")
    padded = torch.empty(416, 1024 + 64, dtype=wq.dtype)[:, :1024]
    padded.copy_(wq)
    cases = {
        "fractional kernelId": (
            xq,
            wq,
            x_scale,
            w_scale,
            sk + 0.5,
            "kernelId must be an integer",
        ),
        "non-dense WQ": (xq, padded, x_scale, w_scale, None, "needs dense"),
        # ceil(1025 / 32) = 33 scale groups, not K // 32 = 32.
        "K=1025 with K // 32 scale groups": (
            a_k,
            b_k,
            x_scale_k[:, : k // 32].contiguous(),
            w_scale_k,
            None,
            "x_scale / w_scale must be",
        ),
    }
    for case, (aa, bb, xs, ws, kid, match) in cases.items():
        try:
            with opus_launch_spy() as launched:
                gemm_a8w8_mxfp8_opus(aa, bb, xs, ws, kernelId=kid)
            rejected = False
        except ValueError as e:
            rejected = match in str(e) and not launched
        assert rejected, f"API accepted: {case}"
        rows.append({"case": case, "path": "rejected", "kid": None, "ok": rejected})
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
    if get_gfx() == "gfx1250":
        test_shared_gate_up()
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
    # Native rows: K a multiple of 256 (of split_k * 256 for split-K).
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
        "gemm_a8w8_mxfp8_bpreshuffle OPUS route paths (native / adapted / fallback)",
        check_opus_route_paths(),
    )
    summarize("OPUS MXFP8 1x32 rejects", check_opus_rejects())
    summarize("OPUS MXFP8 1x32 launch contract", check_opus_launch_contract())
    summarize(
        "OPUS MXFP8 1x32 split-K launchers called directly", check_opus_raw_split_k()
    )
    summarize("OPUS MXFP8 1x32 entry points called directly", check_opus_raw_entry())
    summarize(
        "gemm_a8w8_mxfp8_opus",
        [
            test_opus_api(*mnk, layout)
            for mnk in args.opus_mnk
            for layout in args.layout
        ],
    )
    summarize("a8w8_mxfp8 np kids' M / N / K tails (native)", check_opus_native_tails())
    summarize("gemm_a8w8_mxfp8_opus host adapters", check_opus_api_adapters())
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
    test_gemm_8wave_int64_modes()
    test_mxscale_fused_splitk_workspace_layout()


if __name__ == "__main__":
    main()
