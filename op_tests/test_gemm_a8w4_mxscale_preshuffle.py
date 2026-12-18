# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""FlyDSL mxscale preshuffle GEMM with an MXFP8 A and an MXFP4 B (a8w4, gfx950),
and with an MXFP4 A and an MXFP8 B (a4w8): the kernels, the public ops
gemm_a8w4_mxfp8 / gemm_a4w8_mxfp8, and their DeepGEMM layouts (nt / nn / tn / tt)
with preshuffled or plain activation scales.

The kernels read (nt): a8w4 A fp8 e4m3 [M, K] and B fp4 e2m1 [N, K // 2]; a4w8 A
fp4 [M, K // 2] and B fp8 [N, K]; A row-major, B shuffle_weight(., (16, 16)), both
with per-1x32 e8m0 scales in the shuffle_scale layout ("mfma_tile"). The layout
cases pass A as [K, M] for tn / tt and B as [K, N] for nn / tn (through
prepare_*_weight), and ScaleA preshuffled or as the plain [M, K / 32]. Inputs and
criterion follow op_tests/test_gemm_a8w8_mxfp8_bpreshuffle.py: an fp32 reference
over the quantized operands, checkAllclose at its default rtol / atol, and no
element may miss.

The public ops' gfx950 dispatch is checked on the GPU too:
- test_tuned_dispatch pins small a8w4 / a4w8 tuned tables: a row's kernelName runs
  with the split count it names (an explicit splitk must agree), and a shape with
  no row, or a row whose tile cannot run the shape, takes the heuristic tile;
- test_gemm_mxscale_layout's every layout / scale case is bitwise equal to nt with
  preshuffled scales, i.e. it runs the nt kernel on the nt operands;
- test_rejected_inputs: calls the gfx950 path refuses before any launch;
- test_catalog_ids: a8w4 kernel ids follow every older combo's, a4w8's follow a8w4's.

Usage:
    python3 op_tests/test_gemm_a8w4_mxscale_preshuffle.py
    python3 op_tests/test_gemm_a8w4_mxscale_preshuffle.py -s 32,4608,5120
    python3 op_tests/test_gemm_a8w4_mxscale_preshuffle.py -op_shapes tuned
    python3 op_tests/test_gemm_a8w4_mxscale_preshuffle.py --combos a4w8 --layouts tn
"""

import argparse
import contextlib
import itertools
import os
import re
import tempfile

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.quant import per_1x32_mx_quant_hip, per_group_quant_hip
from aiter.ops.shuffle import shuffle_scale, shuffle_weight
from aiter.test_common import benchmark, checkAllclose, run_perftest
from aiter.utility import fp4_utils

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx950"]
SCALE_GROUP_SIZE = 32
MFMA_TILE_1X32 = {
    "a_scale_block": "1x32",
    "b_scale_block": "1x32",
    "a_scale_layout": "mfma_tile",
    "b_scale_layout": "mfma_tile",
}
SEED = 0
# a8w8's weight is fp8(0.02 * randn) with a w_scale in 2^[-5, -1]. fp4 cannot hold
# 0.02 * randn (it rounds to 0), so the 0.02 ~ 2^-5.6 moves into the scale: fp4(randn)
# codes with a w_scale in 2^[-11, -7].
W_SCALE_E8M0 = (116, 121)
# test_gemm_8wave_preshuffled_scales' A scales, 2^[-3, 3] per row and 32-K group.
X_SCALE_E8M0 = (124, 131)
# A fixed tile_k=128 tile: two K-tiles share each 256-K scale word.
FIXED_TILE = {"tile_m": 32, "tile_n": 64, "tile_k": 128}
# (A, B) dtypes of a combo. An fp4 A needs tile_m * tile_k / 2 to fill whole 4 KiB
# A copies, so a4w8's fixed tile_k=128 tile is 64 rows.
COMBO_DTYPES = {"a8w4": ("fp8", "fp4"), "a4w8": ("fp4", "fp8")}
FIXED_TILES = {"a8w4": FIXED_TILE, "a4w8": {"tile_m": 64, "tile_n": 64, "tile_k": 128}}
# a4w8's weight is fp8(0.02 * randn) with a w_scale in 2^[-5, -1], as a8w8's.
A4W8_W_SCALE_E8M0 = (122, 127)
A4W8_MNK = [(1, 4608, 5120), (32, 5120, 2304), (77, 1792, 5120), (256, 512, 1024)]
LAYOUTS = ["nt", "nn", "tn", "tt"]
SCALE_LAYOUTS = ["preshuffled", "plain"]
# Two shapes per (combo, layout, scale) case; M even, as an fp4 A in a t layout
# packs two rows a byte.
LAYOUT_MNK = [(64, 512, 1024), (130, 4608, 5120)]
# Plain-layout kernel shapes: a t layout's A needs M % 16 (fp8) / M % 32 (fp4).
PLAIN_MNK = [(32, 512, 1024), (96, 512, 1024), (320, 4608, 5120)]
PLAIN_SCALES = ["rowmajor", "transposed"]
# Short K (one 128-K tile; three, an odd count for the double-buffered stage) and
# ragged M tails (1 and 65 for a K-major A; a t layout's A takes M % 16 / % 32).
PLAIN_EDGE_MNK = [(1, 64, 128), (65, 192, 384), (96, 64, 128), (160, 128, 384)]
# Kernel knobs on a 64 x 64 x 128 tile: (wave_m, stages, a_direct, b_direct).
PLAIN_VARIANTS = {
    "default": None,
    "w2x2_s2": (2, 2, False, False),
    "w4x1_s1": (4, 1, False, False),
    "w1x4_s2": (1, 2, False, False),
    "da": (1, 1, True, False),
    "db_s2": (1, 2, False, True),
    "dab": (2, 1, True, True),
}
# quant_prepare_*_weight: weight layouts (nt / tt read W as [N, K], nn / tn as
# [K, N]), input kinds, the shape of the special-value input, and the GEMM M of
# its bitwise check.
QP_LAYOUTS = ["nt", "nn"]
QP_INPUTS = ["randn", "specials"]
QP_SPECIALS_NK = [(256, 512)]
QP_GEMM_M = 32

# DeepSeek-V4.1-Flash (dim 5120) dense FP8xFP4 shapes as (N, K): the shared expert
# gate_up (4608, 5120) and down (5120, 2304); small shapes cover one or two tiles.
DEFAULT_NK = [(256, 512), (512, 1024), (4608, 5120), (5120, 2304)]
DEFAULT_M = [1, 32, 77, 256]
PLACEMENT_MNK = [(64, 256, 512), (77, 512, 1024)]
# The public op's default shapes (x DSV41_M): the gfx950 (N, K) of the FP8
# DeepSeek-V4.1-Flash dense table (model_configs/dsv41_a8w8_blockscale_mxscale_*),
# its attention, indexer, compressor, shared-expert, Engram and DSpark layers and
# their TP / SP shards, less K = 288 / 320 / 576 (the kernel needs K % 128 == 0).
DSV41_DENSE_NK = [
    (512, 5120),
    (640, 5120),
    (1152, 5120),
    (1536, 5120),
    (1792, 5120),
    (2304, 5120),
    (3200, 6144),
    (4096, 1280),
    (4608, 5120),
    (5120, 1024),
    (5120, 1152),
    (5120, 2048),
    (5120, 2304),
    (5120, 4096),
    (5120, 8192),
    (5120, 15360),
    (6400, 6144),
    (8192, 1280),
    (12800, 6144),
    (16384, 1280),
    (25600, 6144),
    (32768, 1280),
]
DSV41_M = [1, 32, 256]
# test_tuned_dispatch's pinned tuned rows, (M, N, K) -> kernelName. Each runnable row
# names a tile the heuristic does not pick, so running it shows the table was read;
# the a8w4 (32, 5120, 2304) row splits K = 2304 seven ways, which it cannot.
PINNED_ROWS = {
    "a8w4": {
        (32, 4608, 5120): "flydsl_mxpsh_32x64x128_F8_F4_B16_w0_x0_sk2",
        (32, 5120, 2304): "flydsl_mxpsh_32x512x256_F8_F4_B16_w0_x0_sk7",
    },
    "a4w8": {(64, 4608, 5120): "flydsl_mxpsh_64x64x256_F4_F8_B16_w0_x0_sk2"},
}
# The pinned rows' shapes and one shape per combo with no row.
TUNED_DISPATCH_CASES = [
    ("a8w4", 32, 4608, 5120),
    ("a8w4", 32, 5120, 2304),
    ("a8w4", 77, 4608, 5120),
    ("a4w8", 64, 4608, 5120),
    ("a4w8", 77, 512, 1024),
]
TUNED_HEADER = (
    "gfx,cu_num,M,N,K,libtype,kernelId,splitK,us,kernelName,tflops,bw,errRatio"
)


def calc_diff(x, y):
    """DeepGEMM's 1 - 2<x,y> / (|x|^2 + |y|^2), reported for reference only."""
    x, y = x.double(), y.double()
    return (1 - 2 * (x * y).sum() / (x * x + y * y).sum()).item()


def random_e8m0(rows, k, bounds):
    return torch.randint(*bounds, (rows, k // SCALE_GROUP_SIZE), dtype=torch.uint8)


def fp4_weight(n, k):
    """fp4(randn) codes [N, K // 2] and a random w_scale [N, K // 32], as uint8."""
    wq = fp4_utils.f32_to_mxfp4(torch.randn(n, k)).view(torch.uint8)
    return wq, random_e8m0(n, k, W_SCALE_E8M0)


def a8w4_operands(m, n, k):
    """randn A quantized per 1x32 (fp8, e8m0) and an fp4(randn) B with a random
    w_scale, as uint8 scales."""
    x = torch.randn(m, k, dtype=dtypes.bf16)
    xq, x_scale = per_group_quant_hip(
        x, quant_dtype=dtypes.fp8, group_size=32, scale_type=dtypes.fp8_e8m0
    )
    wq, w_scale = fp4_weight(n, k)
    return xq, x_scale.view(torch.uint8), wq, w_scale


def a4w8_operands(m, n, k):
    """fp4(randn) A codes [M, K // 2] with A scales in 2^[-3, 3], and a8w8's fp8
    weight: fp8(0.02 * randn) with a w_scale in 2^[-5, -1]."""
    xq = fp4_utils.f32_to_mxfp4(torch.randn(m, k)).view(torch.uint8)
    wq = (torch.randn(n, k) * 0.02).to(dtypes.fp8)
    return (
        xq,
        random_e8m0(m, k, X_SCALE_E8M0),
        wq,
        random_e8m0(n, k, A4W8_W_SCALE_E8M0),
    )


OPERANDS = {"a8w4": a8w4_operands, "a4w8": a4w8_operands}


def op_args(xq, x_scale, wq, w_scale):
    """The public op's operands: shuffle_weight'd B and shuffle_scale'd scales."""
    return (
        xq,
        shuffle_weight(wq, layout=(16, 16)),
        shuffle_scale(x_scale.view(dtypes.fp8_e8m0)),
        shuffle_scale(w_scale.view(dtypes.fp8_e8m0)),
    )


def _deq(q):
    """fp32 values of fp8 codes, or of fp4 codes packed two a byte (uint8)."""
    return fp4_utils.mxfp4_to_f32(q) if q.dtype == torch.uint8 else q.float()


def run_torch(xq, x_scale, wq, w_scale):
    """fp32 reference from row-major 1x32 A- and B-scales."""
    x = _deq(xq) * fp4_utils.e8m0_to_f32(
        x_scale.repeat_interleave(SCALE_GROUP_SIZE, dim=1)
    )
    w = _deq(wq) * fp4_utils.e8m0_to_f32(
        w_scale.repeat_interleave(SCALE_GROUP_SIZE, dim=1)
    )
    return x @ w.T


def fp4_transposed(q):
    """The packed fp4 [C, R // 2] of the transpose of the logical [R, C] matrix that
    q ([R, C // 2], low nibble = even column) holds: a t-layout operand."""
    codes = torch.empty(q.shape[0], 2 * q.shape[1], dtype=torch.uint8)
    codes[:, 0::2], codes[:, 1::2] = q & 0xF, q >> 4
    t = codes.t()
    return (t[:, 0::2] | (t[:, 1::2] << 4)).contiguous()


def _run(xq, wq_sh, xs_sh, ws_sh, out, tile, combo="a8w4"):
    from aiter.ops.flydsl.mxscale_preshuffle_kernels import (
        flydsl_mxscale_preshuffle_gemm,
    )

    a_dtype, b_dtype = COMBO_DTYPES[combo]
    return flydsl_mxscale_preshuffle_gemm(
        xq,
        wq_sh,
        xs_sh,
        ws_sh,
        out,
        a_dtype=a_dtype,
        b_dtype=b_dtype,
        **tile,
        **MFMA_TILE_1X32,
    )


def candidate_tiles(m, n, k, combo="a8w4"):
    """{name: launch params}: the heuristic tile (tile_k 256 / split-K at small M) and,
    when it fits, the fixed tile_k=128 tile."""
    from aiter.ops.flydsl.gemm_tune.flydsl_gemm_mxscale_preshuffle_common import (
        fits_shape,
        instance_valid,
        kernelInstance,
    )
    from aiter.ops.flydsl.mxscale_preshuffle_kernels import _heuristic_tile

    a_dtype, b_dtype = COMBO_DTYPES[combo]
    tiles = {}
    ki = _heuristic_tile(
        a_dtype, b_dtype, m, n, k, tuple(sorted(MFMA_TILE_1X32.items()))
    )
    assert ki is not None, f"no cataloged {combo} mxpsh tile fits M={m} N={n} K={k}"
    tiles[ki.name] = {
        "tile_m": ki.tile_m,
        "tile_n": ki.tile_n,
        "tile_k": ki.tile_k,
        "waves_per_eu": ki.waves_per_eu,
        "xcd_swizzle": ki.xcd_swizzle,
        "split_k": ki.split_k,
    }
    fixed_tile = FIXED_TILES[combo]
    fixed = kernelInstance(
        **fixed_tile,
        a_dtype=a_dtype,
        b_dtype=b_dtype,
        out_dtype="bf16",
        waves_per_eu=0,
    )
    if instance_valid(fixed) and fits_shape(fixed, m, n, k, **MFMA_TILE_1X32):
        tiles.setdefault(fixed.name, dict(fixed_tile))
    return tiles


def run_candidates(xq, x_scale, wq, w_scale, ref, dtype, msg, combo="a8w4"):
    """Every candidate tile on the shuffled operands: (summary columns, {name: out})."""
    a_fp4 = combo == "a4w8"
    m, k = xq.shape[0], xq.shape[1] * (2 if a_fp4 else 1)
    n = wq.shape[0]
    wq_sh = shuffle_weight(wq, layout=(16, 16))
    xs_sh = shuffle_scale(x_scale.view(dtypes.fp8_e8m0)).view(torch.uint8)
    ws_sh = shuffle_scale(w_scale.view(dtypes.fp8_e8m0)).view(torch.uint8)
    flops = 2 * m * n * k
    a_bytes, b_bytes = (m * k // 2, n * k) if a_fp4 else (m * k, n * k // 2)
    nbytes = a_bytes + b_bytes + m * n * dtype.itemsize
    ret, outs = {"gfx": get_gfx_runtime()}, {}
    for i, (name, tile) in enumerate(candidate_tiles(m, n, k, combo).items()):
        # NaN-filled: an unwritten element fails the comparison.
        out = torch.full((m, n), float("nan"), dtype=dtype)
        out, us = run_perftest(_run, xq, wq_sh, xs_sh, ws_sh, out, tile, combo)
        err = checkAllclose(ref, out.float(), msg=f"{name} {msg}: ")
        assert err == 0, f"{name} {msg}: {err:.2%} off the fp32 reference"
        col = "heuristic" if i == 0 else "tile_k128"
        ret[f"{col} kernel"] = name
        ret[f"{col} us"] = round(us, 2)
        ret[f"{col} TFLOPS"] = round(flops / us / 1e6, 1)
        ret[f"{col} TB/s"] = round(nbytes / us / 1e6, 2)
        ret[f"{col} err"] = err
        ret[f"{col} calc_diff"] = calc_diff(out, ref)
        outs[col] = out
    return ret, outs


@benchmark()
def test_gemm_a8w4_mxscale(m, n, k, dtype):
    torch.manual_seed(SEED)
    xq, x_scale, wq, w_scale = a8w4_operands(m, n, k)
    ref = run_torch(xq, x_scale, wq, w_scale)
    return run_candidates(xq, x_scale, wq, w_scale, ref, dtype, f"M={m} N={n} K={k}")[0]


@benchmark()
def test_gemm_a4w8_mxscale(m, n, k, dtype):
    """test_gemm_a8w4_mxscale for an fp4 A and an fp8 B."""
    torch.manual_seed(SEED)
    xq, x_scale, wq, w_scale = a4w8_operands(m, n, k)
    ref = run_torch(xq, x_scale, wq, w_scale)
    msg = f"a4w8 M={m} N={n} K={k}"
    return run_candidates(xq, x_scale, wq, w_scale, ref, dtype, msg, "a4w8")[0]


@benchmark()
def test_scale_placement(m, n, k, combo="a8w4"):
    """Random A and B scales per row and 32-K group; the reference with either scale
    tensor moved by one K group or one row must then miss most elements, so err == 0
    above means each scale reached its own row and K group."""
    torch.manual_seed(SEED)
    if combo == "a8w4":
        xq = torch.randn(m, k).to(dtypes.fp8)
        x_scale = random_e8m0(m, k, X_SCALE_E8M0)
        wq, w_scale = fp4_weight(n, k)
    else:
        xq, x_scale, wq, w_scale = a4w8_operands(m, n, k)
    ref = run_torch(xq, x_scale, wq, w_scale)
    msg = f"{combo} placement M={m} N={n} K={k}"
    ret, outs = run_candidates(xq, x_scale, wq, w_scale, ref, dtypes.bf16, msg, combo)
    misplaced = {
        "x_scale K+1": run_torch(xq, x_scale.roll(1, 1), wq, w_scale),
        "x_scale row+1": run_torch(xq, x_scale.roll(1, 0), wq, w_scale),
        "w_scale K+1": run_torch(xq, x_scale, wq, w_scale.roll(1, 1)),
        "w_scale row+1": run_torch(xq, x_scale, wq, w_scale.roll(1, 0)),
    }
    out = outs["heuristic"].float()
    for name, wrong in misplaced.items():
        miss = checkAllclose(wrong, out, msg=f"{msg} vs {name}: ", printLog=False)
        assert miss > 0.5, f"{msg}: {name} misses only {miss:.2%}, too weak a check"
        ret[f"{name} miss"] = miss
    return ret


@benchmark()
def test_gemm_a8w4_mxfp8(m, n, k, dtype):
    """The public op as a caller runs it: no kernelName, so the tuned row of this GPU
    or the heuristic picks the tile; once into a new tensor, once into out=."""
    from aiter.ops.gemm_op_a8w4 import _mxscale_kernel_name_gfx950, gemm_a8w4_mxfp8

    torch.manual_seed(SEED)
    xq, x_scale, wq, w_scale = a8w4_operands(m, n, k)
    ref = run_torch(xq, x_scale, wq, w_scale)
    args = (
        xq,
        shuffle_weight(wq, layout=(16, 16)),
        shuffle_scale(x_scale.view(dtypes.fp8_e8m0)),
        shuffle_scale(w_scale.view(dtypes.fp8_e8m0)),
    )
    # NaN-filled: an unwritten element fails the comparison.
    out = torch.full((m, n), float("nan"), dtype=dtype)
    candidates = {
        "op": lambda: gemm_a8w4_mxfp8(*args, dtype=dtype),
        "op out=": lambda: gemm_a8w4_mxfp8(*args, out=out),
    }
    ret = {
        "gfx": get_gfx_runtime(),
        "kernel": _mxscale_kernel_name_gfx950("a8w4", m, n, k),
    }
    for name, fn in candidates.items():
        got, us = run_perftest(fn)
        err = checkAllclose(ref, got.float(), msg=f"{name} M={m} N={n} K={k}: ")
        assert err == 0, f"{name} M={m} N={n} K={k}: {err:.2%} off the fp32 reference"
        assert got.shape == (m, n) and got.dtype == dtype
        ret[f"{name} us"] = round(us, 2)
        ret[f"{name} TFLOPS"] = round(2 * m * n * k / us / 1e6, 1)
        ret[f"{name} TB/s"] = round((m * k + n * k // 2 + m * n * 2) / us / 1e6, 2)
        ret[f"{name} err"] = err
    return ret


@benchmark()
def test_gemm_a4w8_mxfp8(m, n, k, dtype):
    """test_gemm_a8w4_mxfp8 for gemm_a4w8_mxfp8 (fp4 A x fp8 B)."""
    from aiter.ops.gemm_op_a8w4 import _mxscale_kernel_name_gfx950, gemm_a4w8_mxfp8

    torch.manual_seed(SEED)
    xq, x_scale, wq, w_scale = a4w8_operands(m, n, k)
    ref = run_torch(xq, x_scale, wq, w_scale)
    args = (
        xq,
        shuffle_weight(wq, layout=(16, 16)),
        shuffle_scale(x_scale.view(dtypes.fp8_e8m0)),
        shuffle_scale(w_scale.view(dtypes.fp8_e8m0)),
    )
    # NaN-filled: an unwritten element fails the comparison.
    out = torch.full((m, n), float("nan"), dtype=dtype)
    candidates = {
        "op": lambda: gemm_a4w8_mxfp8(*args, dtype=dtype),
        "op out=": lambda: gemm_a4w8_mxfp8(*args, out=out),
    }
    ret = {
        "gfx": get_gfx_runtime(),
        "kernel": _mxscale_kernel_name_gfx950("a4w8", m, n, k),
    }
    for name, fn in candidates.items():
        got, us = run_perftest(fn)
        err = checkAllclose(ref, got.float(), msg=f"a4w8 {name} M={m} N={n} K={k}: ")
        assert err == 0, f"a4w8 {name} M={m} N={n} K={k}: {err:.2%} off the reference"
        assert got.shape == (m, n) and got.dtype == dtype
        ret[f"{name} us"] = round(us, 2)
        ret[f"{name} TFLOPS"] = round(2 * m * n * k / us / 1e6, 1)
        ret[f"{name} TB/s"] = round((m * k // 2 + n * k + m * n * 2) / us / 1e6, 2)
        ret[f"{name} err"] = err
    return ret


@benchmark()
def test_gemm_mxscale_layout(m, n, k, combo, layout, scale):
    """The public op in a DeepGEMM layout, with preshuffled or plain activation
    scales: A passed as [M, K] (n) or [K, M] (t), B as [N, K] (t) or [K, N] (n)
    through prepare_*_weight, ScaleA shuffle_scale'd by the caller (preshuffled) or
    the plain [M, K/32] (plain). An fp4 operand in a transposed layout is packed
    along M / N, built here independently of the op. Graded as the nt cases. The
    timing covers the GEMM call only: prepare_*_weight runs before it, as for an
    inference weight prepared at load."""
    from aiter.ops import gemm_op_a8w4 as op

    torch.manual_seed(SEED)
    xq, x_scale, wq, w_scale = OPERANDS[combo](m, n, k)
    ref = run_torch(xq, x_scale, wq, w_scale)
    a_fp4 = combo == "a4w8"
    if layout[0] == "n":
        A = xq
    else:
        A = fp4_transposed(xq) if a_fp4 else xq.t().contiguous()
    if layout[1] == "t":
        B = wq
    else:
        B = wq.t().contiguous() if a_fp4 else fp4_transposed(wq)
    prepare = op.prepare_a4w8_weight if a_fp4 else op.prepare_a8w4_weight
    gemm = op.gemm_a4w8_mxfp8 if a_fp4 else op.gemm_a8w4_mxfp8
    b, b_scale = prepare(B, w_scale.view(dtypes.fp8_e8m0), layout)
    preshuffled = scale == "preshuffled"
    a_scale = x_scale.view(dtypes.fp8_e8m0)
    if preshuffled:
        a_scale = shuffle_scale(a_scale)
    got, us = run_perftest(
        gemm, A, b, a_scale, b_scale, layout=layout, a_scale_preshuffled=preshuffled
    )
    msg = f"{combo} {layout} {scale} M={m} N={n} K={k}"
    err = checkAllclose(ref, got.float(), msg=f"{msg}: ")
    assert err == 0, f"{msg}: {err:.2%} off the fp32 reference"
    assert got.shape == (m, n)
    b_nt, b_scale_nt = prepare(wq, w_scale.view(dtypes.fp8_e8m0), "nt")
    nt = gemm(xq, b_nt, shuffle_scale(x_scale.view(dtypes.fp8_e8m0)), b_scale_nt)
    assert torch.equal(got, nt), f"{msg}: differs from nt, so it ran another path"
    a_bytes, b_bytes = (m * k // 2, n * k) if a_fp4 else (m * k, n * k // 2)
    nbytes = a_bytes + b_bytes + m * n * got.element_size()
    return {
        "gfx": get_gfx_runtime(),
        "us": round(us, 2),
        "TFLOPS": round(2 * m * n * k / us / 1e6, 1),
        "TB/s": round(nbytes / us / 1e6, 2),
        "err": err,
    }


def plain_operands(combo, layout, xq, x_scale, wq, w_scale, scales):
    """A, B, ScaleA, ScaleB as a quantizer writes them for a layout, built here
    independently of the op: A [M, K] (n) or [K, M] (t), B [N, K] (t) or [K, N]
    (n), an fp4 operand packed two a byte along its last dim. The scales are
    [rows, K/32] (``rowmajor``) or the transposed view of a [K/32, rows] tensor
    (``transposed``)."""
    a_fp4 = combo == "a4w8"
    if layout[0] == "n":
        A = xq
    else:
        A = fp4_transposed(xq) if a_fp4 else xq.t().contiguous()
    if layout[1] == "t":
        B = wq
    else:
        B = wq.t().contiguous() if a_fp4 else fp4_transposed(wq)
    sa, sb = x_scale.view(dtypes.fp8_e8m0), w_scale.view(dtypes.fp8_e8m0)
    if scales == "transposed":
        sa, sb = sa.t().contiguous().t(), sb.t().contiguous().t()
    return A, B, sa, sb


@benchmark()
def test_gemm_mxscale_plain(m, n, k, combo, layout, scales):
    """The public op on plain quantized operands and scales (b_preshuffled=False),
    read in place by the plain-layout kernel: graded against the fp32 reference
    into a NaN-filled out, and the call without out against it. ``vs prepared nt``
    says whether the bf16 result equals the prepared nt path's bit for bit. The
    time is a hot-cache average and ``TB/s`` the effective bandwidth over the
    operand and output bytes."""
    from aiter.ops import gemm_op_a8w4 as op

    torch.manual_seed(SEED)
    xq, x_scale, wq, w_scale = OPERANDS[combo](m, n, k)
    ref = run_torch(xq, x_scale, wq, w_scale)
    A, B, sa, sb = plain_operands(combo, layout, xq, x_scale, wq, w_scale, scales)
    gemm = op.gemm_a4w8_mxfp8 if combo == "a4w8" else op.gemm_a8w4_mxfp8
    kw = {"layout": layout, "a_scale_preshuffled": False, "b_preshuffled": False}
    out = torch.full((m, n), float("nan"), dtype=dtypes.bf16)
    got, us = run_perftest(gemm, A, B, sa, sb, out=out, **kw)
    msg = f"plain {combo} {layout} {scales} M={m} N={n} K={k}"
    assert got.data_ptr() == out.data_ptr(), f"{msg}: the result is not out"
    err = checkAllclose(ref, out.float(), msg=f"{msg}: ")
    assert err == 0, f"{msg}: {err:.2%} off the fp32 reference"
    new = gemm(A, B, sa, sb, **kw)
    assert torch.equal(new, out), f"{msg}: the call without out differs"
    prepare = op.prepare_a4w8_weight if combo == "a4w8" else op.prepare_a8w4_weight
    b_nt, sb_nt = prepare(wq, w_scale.view(dtypes.fp8_e8m0), "nt")
    nt = gemm(xq, b_nt, shuffle_scale(x_scale.view(dtypes.fp8_e8m0)), sb_nt)
    a_bytes, b_bytes = (m * k // 2, n * k) if combo == "a4w8" else (m * k, n * k // 2)
    nbytes = a_bytes + b_bytes + m * n * out.element_size()
    return {
        "gfx": get_gfx_runtime(),
        "us": round(us, 2),
        "TFLOPS": round(2 * m * n * k / us / 1e6, 1),
        "TB/s": round(nbytes / us / 1e6, 2),
        "err": err,
        "vs prepared nt": "bitwise" if torch.equal(out, nt) else "differs",
    }


def plain_variant_ok(combo, layout, m, variant):
    """Whether a PLAIN_VARIANTS entry applies: a direct operand must be K-major,
    and a t layout's A needs M % 16 (fp8) / M % 32 (fp4)."""
    if layout[0] == "t" and m % (32 if combo == "a4w8" else 16):
        return False
    knobs = PLAIN_VARIANTS[variant]
    if knobs is None:
        return True
    _, _, a_direct, b_direct = knobs
    return (not a_direct or layout[0] == "n") and (not b_direct or layout[1] == "t")


@benchmark()
def test_gemm_mxscale_plain_edges(m, n, k, combo, layout, variant):
    """Plain operands at short K and ragged M, through the default kernel choice
    and an explicit 64 x 64 x 128 kernel per knob (wave layout, double-buffered
    stage, operands read straight from memory), graded as test_gemm_mxscale_plain:
    the fp32 reference into a NaN-filled out."""
    from aiter.ops import gemm_op_a8w4 as op
    from aiter.ops.flydsl.mxscale_plain_kernels import plain_kernel_name

    torch.manual_seed(SEED)
    xq, x_scale, wq, w_scale = OPERANDS[combo](m, n, k)
    ref = run_torch(xq, x_scale, wq, w_scale)
    A, B, sa, sb = plain_operands(combo, layout, xq, x_scale, wq, w_scale, "rowmajor")
    gemm = op.gemm_a4w8_mxfp8 if combo == "a4w8" else op.gemm_a8w4_mxfp8
    knobs = PLAIN_VARIANTS[variant]
    name = ""
    if knobs is not None:
        a_dtype, b_dtype = COMBO_DTYPES[combo]
        name = plain_kernel_name(64, 64, 128, a_dtype, b_dtype, layout, "bf16", *knobs)
    out = torch.full((m, n), float("nan"), dtype=dtypes.bf16)
    gemm(
        A,
        B,
        sa,
        sb,
        kernelName=name,
        out=out,
        layout=layout,
        a_scale_preshuffled=False,
        b_preshuffled=False,
    )
    msg = f"plain edge {combo} {layout} {variant} M={m} N={n} K={k}"
    err = checkAllclose(ref, out.float(), msg=f"{msg}: ")
    assert err == 0, f"{msg}: {err:.2%} off the fp32 reference"
    return {"gfx": get_gfx_runtime(), "kernel": name or "default", "err": err}


# Item 9's training GEMMs of a linear layer (M, N, K): forward Y = X W^T (nt), dgrad
# dX = dY W (nn), wgrad dW = dY^T X (tn), and tt.
TRAINING_CASES = [
    ("forward", "nt", (4096, 4608, 5120)),
    ("dgrad", "nn", (4096, 5120, 4608)),
    ("wgrad", "tn", (4608, 5120, 4096)),
    ("tt", "tt", (4096, 4608, 5120)),
]


def gpu_kernel_count(fn):
    """GPU kernels one call of ``fn`` launches."""
    from torch.profiler import ProfilerActivity, profile

    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return sum(
        1
        for e in prof.events()
        if e.device_type == torch.autograd.DeviceType.CUDA
        and not e.name.startswith("Memcpy")
        and not e.name.startswith("Memset")
    )


@benchmark()
def test_plain_training_cost(workload, layout, m, n, k, combo):
    """Whole GPU cost a call from quantized operands, per item 9:

    - ``prepared nt``: A [M, K], B and the scales prepared once outside the timing
      (inference's static weight);
    - ``convert``: from the plain operands and scales of ``layout``, every call
      pays prepare_*_weight and the op's A transpose / ScaleA shuffle (the path
      before the plain-layout kernel);
    - ``plain``: the same plain operands read in place (b_preshuffled=False).

    Quantization is outside all three. Each is graded against the fp32 reference.
    Times are run_perftest's averages over repeated calls of the same closure,
    so caches are warm (hot-cache times, not a cold first call); ``TB/s`` is the
    effective bandwidth, the minimum operand + output bytes over that time, not
    the bytes a conversion path actually moves."""
    from aiter.ops import gemm_op_a8w4 as op

    torch.manual_seed(SEED)
    xq, x_scale, wq, w_scale = OPERANDS[combo](m, n, k)
    ref = run_torch(xq, x_scale, wq, w_scale)
    A, B, sa, sb = plain_operands(combo, layout, xq, x_scale, wq, w_scale, "rowmajor")
    a_fp4 = combo == "a4w8"
    gemm = op.gemm_a4w8_mxfp8 if a_fp4 else op.gemm_a8w4_mxfp8
    prepare = op.prepare_a4w8_weight if a_fp4 else op.prepare_a8w4_weight
    b_nt, sb_nt = prepare(wq, w_scale.view(dtypes.fp8_e8m0), "nt")
    sa_nt = shuffle_scale(x_scale.view(dtypes.fp8_e8m0))

    def convert():
        b, b_scale = prepare(B, sb, layout)
        return gemm(A, b, sa, b_scale, layout=layout, a_scale_preshuffled=False)

    paths = {
        "prepared nt": lambda: gemm(xq, b_nt, sa_nt, sb_nt),
        "convert": convert,
        "plain": lambda: gemm(
            A, B, sa, sb, layout=layout, a_scale_preshuffled=False, b_preshuffled=False
        ),
    }
    a_bytes, b_bytes = (m * k // 2, n * k) if a_fp4 else (m * k, n * k // 2)
    nbytes = a_bytes + b_bytes + m * n * 2
    ret = {"gfx": get_gfx_runtime()}
    for name, fn in paths.items():
        got, us = run_perftest(fn)
        msg = f"{name} {combo} {workload} {layout} M={m} N={n} K={k}"
        err = checkAllclose(ref, got.float(), msg=f"{msg}: ")
        assert err == 0, f"{msg}: {err:.2%} off the fp32 reference"
        ret[f"{name} us"] = round(us, 2)
        ret[f"{name} TFLOPS"] = round(2 * m * n * k / us / 1e6, 1)
        ret[f"{name} TB/s"] = round(nbytes / us / 1e6, 2)
        ret[f"{name} kernels"] = gpu_kernel_count(fn)
        ret[f"{name} err"] = err
    return ret


@contextlib.contextmanager
def pinned_tuned_tables(rows=PINNED_ROWS):
    """Point the a8w4 / a4w8 tuned lookups at tables holding only ``rows`` for this
    GPU, and back at the shipped ones afterwards."""
    from aiter.jit.core import AITER_CONFIGS
    from aiter.jit.utils.chip_info import get_cu_num
    from aiter.ops import gemm_op_a8w4 as op

    def clear():
        AITER_CONFIGS.get_config_file.cache_clear()
        op._load_mxscale_tuned.cache_clear()
        op._mxscale_kernel_name_gfx950.cache_clear()

    envs = {
        combo: f"AITER_CONFIG_GEMM_{combo.upper()}_MXSCALE_BPRESHUFFLE"
        for combo in rows
    }
    saved = {env: os.environ.get(env) for env in envs.values()}
    with tempfile.TemporaryDirectory() as directory:
        for combo, table in rows.items():
            path = os.path.join(
                directory, f"{combo}_mxscale_bpreshuffle_tuned_gemm.csv"
            )
            with open(path, "w") as f:
                f.write(TUNED_HEADER + "\n")
                for (m, n, k), name in table.items():
                    sk = re.search(r"_sk(\d+)", name).group(1)
                    f.write(
                        f"{get_gfx_runtime()},{get_cu_num()},{m},{n},{k},flydsl,0,"
                        f"{sk},0,{name},0,0,0\n"
                    )
            os.environ[envs[combo]] = path
        clear()
        try:
            yield
        finally:
            for env, value in saved.items():
                if value is None:
                    os.environ.pop(env, None)
                else:
                    os.environ[env] = value
            clear()


@benchmark()
def test_tuned_dispatch(combo, m, n, k):
    """The public op with no kernelName under pinned_tuned_tables: a runnable row's
    kernelName runs, with the split count the name carries; no row, or a row that
    cannot run the shape, runs the heuristic tile. An explicit splitk of another
    count skips the row and runs a heuristic tile of that count (as gfx1250 skips
    incompatible CSV kernels); with an explicit kernelName it must agree."""
    from aiter.ops import gemm_op_a8w4 as op
    from aiter.ops.flydsl import mxscale_preshuffle_kernels as mk

    a_fp4 = combo == "a4w8"
    gemm = op.gemm_a4w8_mxfp8 if a_fp4 else op.gemm_a8w4_mxfp8
    launch_params = mk.a4w8_launch_params if a_fp4 else mk.a8w4_launch_params
    pick = mk.pick_a4w8_kernel_name_gfx950 if a_fp4 else mk.pick_a8w4_kernel_name_gfx950
    row = PINNED_ROWS[combo].get((m, n, k))
    tuned = row is not None and launch_params(row, m, n, k) is not None
    want = row if tuned else pick(m, n, k)
    assert not tuned or want != pick(m, n, k), f"{row} is the heuristic tile too"
    name = op._mxscale_kernel_name_gfx950(combo, m, n, k)
    msg = f"{combo} M={m} N={n} K={k}"
    assert name == want, f"{msg}: dispatched {name}, expected {want}"
    split_k = launch_params(name, m, n, k)[-1]

    torch.manual_seed(SEED)
    xq, x_scale, wq, w_scale = OPERANDS[combo](m, n, k)
    ref = run_torch(xq, x_scale, wq, w_scale)
    args = op_args(xq, x_scale, wq, w_scale)
    got, us = run_perftest(gemm, *args)
    err = checkAllclose(ref, got.float(), msg=f"{msg}: ")
    assert err == 0, f"{msg}: {err:.2%} off the fp32 reference"
    assert torch.equal(gemm(*args, splitk=split_k), got)
    other = split_k + 1
    alt = op._mxscale_kernel_name_gfx950(combo, m, n, k, other)
    if alt is not None:
        assert launch_params(alt, m, n, k)[-1] == other, f"{msg}: {alt}"
        alt_err = checkAllclose(
            ref, gemm(*args, splitk=other).float(), msg=f"{msg} splitk={other}: "
        )
        assert alt_err == 0, f"{msg} splitk={other}: {alt_err:.2%} off the reference"
    try:
        gemm(*args, kernelName=name, splitk=other)
    except ValueError as e:
        assert "disagrees" in str(e), f"{msg}: {e}"
    else:
        raise AssertionError(f"{msg}: splitk={other} ran {name}")
    a_bytes, b_bytes = (m * k // 2, n * k) if a_fp4 else (m * k, n * k // 2)
    return {
        "gfx": get_gfx_runtime(),
        "source": "tuned" if tuned else "heuristic",
        "kernel": name,
        "splitK": split_k,
        "splitK+1 kernel": alt,
        "us": round(us, 2),
        "TFLOPS": round(2 * m * n * k / us / 1e6, 1),
        "TB/s": round((a_bytes + b_bytes + m * n * 2) / us / 1e6, 2),
        "err": err,
    }


def test_rejected_inputs(m=64, n=512, k=1024):
    """Calls the gfx950 path must refuse before any launch: the kernels read raw
    addresses and bytes, so a wrong shape, dtype, device, kernel or split would
    otherwise run on the wrong data."""
    from aiter.ops import gemm_op_a8w4 as op
    from aiter.ops.flydsl.mxscale_preshuffle_kernels import run_gemm_a8w4_gfx950

    torch.manual_seed(SEED)
    xq, x_scale, wq, w_scale = a8w4_operands(m, n, k)
    a8 = op_args(xq, x_scale, wq, w_scale)
    a4 = op_args(*a4w8_operands(m, n, k))
    g8, g4 = op.gemm_a8w4_mxfp8, op.gemm_a4w8_mxfp8
    b, sa, sb = a8[1:]
    bf16 = dtypes.bf16
    cases = [
        (
            "a_preshuffle=True",
            lambda: g8(*a8, a_preshuffle=True),
            NotImplementedError,
            "row-major A",
        ),
        ("N % 32", lambda: g8(xq, b[: n - 16], sa, sb), NotImplementedError, r"N % 32"),
        (
            "fp32 output",
            lambda: g8(*a8, dtype=torch.float32),
            NotImplementedError,
            "dtype",
        ),
        (
            "out shape",
            lambda: g8(*a8, out=torch.empty(m // 2, n, dtype=bf16)),
            ValueError,
            "out must be",
        ),
        (
            "a4w8 kernelName",
            lambda: g8(*a8, kernelName=PINNED_ROWS["a4w8"][(64, 4608, 5120)]),
            ValueError,
            "not an a8w4",
        ),
        (
            "splitk vs kernelName",
            lambda: g8(
                *a8, kernelName="flydsl_mxpsh_32x64x128_F8_F4_B16_w0_x0_sk1", splitk=2
            ),
            ValueError,
            "disagrees",
        ),
        (
            "int8 A",
            lambda: g8(xq.view(torch.int8), b, sa, sb),
            ValueError,
            "A must be fp8",
        ),
        (
            "short a_scale",
            lambda: g8(xq, b, sa[:16], sb),
            ValueError,
            "preshuffled ScaleA",
        ),
        (
            "plain ScaleA as preshuffled",
            lambda: g8(xq, b, x_scale.view(dtypes.fp8_e8m0), sb),
            ValueError,
            "preshuffled ScaleA",
        ),
        (
            "positional out",
            lambda: g8(*a8, bf16, None, "", None, torch.empty(m, n, dtype=bf16)),
            (TypeError, RuntimeError),
            "positional",
        ),
        (
            "strided Out at the launch",
            lambda: run_gemm_a8w4_gfx950(
                xq,
                b,
                sa,
                sb,
                torch.empty(m, 2 * n, dtype=bf16)[:, :n],
                "flydsl_mxpsh_32x64x128_F8_F4_B16_w0_x0_sk1",
            ),
            ValueError,
            "Out must be",
        ),
        (
            "plain ScaleA shape",
            lambda: g8(
                xq,
                b,
                x_scale.view(dtypes.fp8_e8m0)[:, :-1],
                sb,
                a_scale_preshuffled=False,
            ),
            ValueError,
            "plain ScaleA",
        ),
        ("layout", lambda: g8(*a8, layout="NT"), ValueError, "layout"),
        (
            "a4w8 N % 32",
            lambda: g4(a4[0], torch.empty(n + 16, k, dtype=dtypes.fp8), *a4[2:]),
            NotImplementedError,
            r"N % 32",
        ),
        ("a4w8 fp8 A", lambda: g4(xq, *a4[1:]), ValueError, "A must be fp4"),
        # The dispatcher reports an extra positional argument as a RuntimeError.
        (
            "a4w8 positional kernelName",
            lambda: g4(*a4, bf16, "x"),
            (TypeError, RuntimeError),
            "positional",
        ),
    ]
    cases += [
        (
            "ScaleB shape",
            lambda: g8(xq, b, sa, sb[:, :-1]),
            ValueError,
            "ScaleB",
        ),
    ]
    if xq.is_cuda:  # host operands next to a device A
        cases.append(
            (
                "host B",
                lambda: g8(xq, b.cpu(), sa, sb),
                ValueError,
                "B is on",
            )
        )
        cases.append(
            (
                "host ScaleB",
                lambda: g8(xq, b, sa, sb.cpu()),
                ValueError,
                "ScaleB is on",
            )
        )
    if xq.is_cuda:  # a host out next to a device A
        cases.append(
            (
                "out device",
                lambda: g8(*a8, out=torch.empty(m, n, dtype=bf16, device="cpu")),
                ValueError,
                "out is on",
            )
        )
    for label, call, exc, match in cases:
        try:
            call()
        except exc as e:
            assert re.search(match, str(e)), f"{label}: raised {e!r}"
            continue
        raise AssertionError(f"{label}: not rejected")
    assert g8(xq[:0], b, sa, sb).shape == (0, n)
    aiter.logger.info("gfx950 a8w4 / a4w8: %d invalid calls rejected", len(cases))


def test_catalog_ids():
    """The combos appended to the mxpsh catalog are numbered after every older
    base entry, a8w4 then a4w8, so the kernel ids tuned CSVs record keep their
    meaning; neither has an _fsk / _pf variant."""
    from aiter.ops.flydsl.gemm_tune import flydsl_gemm_mxscale_preshuffle_common as cat

    base = {i: ki for i, ki in cat.kernels_list.items() if i < cat.KERNEL_ID_BASE_8WAVE}
    ids = {
        combo: [i for i, ki in base.items() if (ki.a_dtype, ki.b_dtype) == dts]
        for combo, dts in COMBO_DTYPES.items()
    }
    appended = set(cat._APPENDED_COMBOS)
    older = [i for i, ki in base.items() if (ki.a_dtype, ki.b_dtype) not in appended]
    assert ids["a8w4"] and min(ids["a8w4"]) > max(older), "a8w4 ids interleave"
    assert ids["a4w8"] and min(ids["a4w8"]) > max(ids["a8w4"]), "a4w8 ids interleave"
    assert max(base) == max(ids["a4w8"]), "a4w8 is the last appended combo"
    for combo, dts in COMBO_DTYPES.items():
        every = [
            ki for ki in cat.kernels_list.values() if (ki.a_dtype, ki.b_dtype) == dts
        ]
        assert len(every) == len(ids[combo]), f"{combo} has an _fsk / _pf variant"
    aiter.logger.info(
        "catalog ids: older <= %d < a8w4 %d-%d < a4w8 %d-%d",
        max(older),
        min(ids["a8w4"]),
        max(ids["a8w4"]),
        min(ids["a4w8"]),
        max(ids["a4w8"]),
    )


def test_tuner_tasks_run_their_generator(m=32, n=256, k=512):
    """No GPU: each tuner's tasks (a8w4 and --combo fp4,fp8) call their generator
    as mp_tuner's work_group does, gen(*gen_args, device=...), and it returns every
    key the task's kernel and reference read."""
    import importlib.util
    import types

    path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "csrc",
        "gemm_a8w4_mxscale_bpreshuffle",
        "gemm_a8w4_mxscale_bpreshuffle_tune.py",
    )
    spec = importlib.util.spec_from_file_location("gemm_a8w4_mxscale_tune", path)
    tune = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tune)
    tasks = []
    tune.mp_tuner = lambda batch, *a, **kw: tasks.extend(batch) or []
    args = types.SimpleNamespace(
        warmup=1, mp=1, shape_grouped=False, errRatio=0.05, timeout=None, verbose=False
    )
    key = ["gfx", "cu_num", "M", "N", "K"]
    result = ["libtype", "kernelId", "splitK", "us", "kernelName"]
    result += ["tflops", "bw", "errRatio"]
    for cls in (
        tune.GemmA8W4MxscaleBpreshuffleTuner,
        tune.GemmA4W8MxscaleBpreshuffleTuner,
    ):
        tuner = cls(f"{cls.TAG}_mxscale_bpreshuffle_tuned_gemm", key, result)
        cands = tune.candidates(m, n, k, combo=cls.COMBO)[:1]
        assert cands, f"{cls.TAG}: no candidate for M={m} N={n} K={k}"
        tasks.clear()
        tuner._run({(m, n, k): cands}, "gfx950", 256, args, 1, False)
        assert len(tasks) == 1
        _, gen, gen_args, _, run_args, *_rest = tasks[0]
        ref_args = tasks[0][7]
        with torch.device("cpu"):
            data = gen(*gen_args, device="cpu")
        missing = (set(run_args[0]) | set(ref_args[0])) - set(data)
        assert not missing, f"{cls.TAG}: generator lacks {sorted(missing)}"
        assert tuple(data["out"].shape) == (m, n), cls.TAG
    aiter.logger.info("tuner tasks: generators take mp_tuner's call")


def test_prepare_rejects_bad_scales(n=64, k=512):
    """prepare_{a8w4,a4w8}_weight check the original B and ScaleB before any
    reinterpretation or padding, in every layout: a ScaleB missing a row or a
    group, of another dtype, transposed, or a plain one passed as preshuffled."""
    from aiter.ops import gemm_op_a8w4 as op

    rejected = 0
    for combo, layout in itertools.product(COMBO_DTYPES, LAYOUTS):
        b_fp4 = combo == "a8w4"
        prepare = op.prepare_a8w4_weight if b_fp4 else op.prepare_a4w8_weight
        rows, cols = (k, n) if layout[1] == "n" else (n, k)
        if b_fp4:
            b = torch.zeros(rows, cols // 2, dtype=torch.uint8)
        else:
            b = torch.zeros(rows, cols, dtype=dtypes.fp8)
        good = torch.full((n, k // 32), 127, dtype=torch.uint8)
        prepare(b, good, layout)
        pre = shuffle_scale(good.view(dtypes.fp8_e8m0))
        prepare(b, pre, layout, w_scale_preshuffled=True)
        bad = {
            "missing group": good[:, :-1],
            "missing row": good[:-1],
            "float32": good.float(),
            "transposed": good.t().contiguous(),
            "plain as preshuffled": None,
        }
        for label, scale in bad.items():
            kwargs = {}
            if scale is None:
                scale, kwargs = good, {"w_scale_preshuffled": True}
            try:
                prepare(b, scale, layout, **kwargs)
            except ValueError as e:
                assert "ScaleB" in str(e), f"{combo} {layout} {label}: {e}"
                rejected += 1
                continue
            raise AssertionError(f"{combo} {layout} {label}: ScaleB accepted")
        try:
            prepare(b.float(), good, layout)
        except ValueError as e:
            assert "B must be" in str(e), f"{combo} {layout} float32 B: {e}"
            rejected += 1
        else:
            raise AssertionError(f"{combo} {layout} float32 B accepted")
    aiter.logger.info("prepare_*_weight: %d bad B / ScaleB inputs rejected", rejected)


# Kernel names with one bad field each (a8w4 / a4w8 base names that run 64x512x1024).
BAD_KERNEL_FIELDS = {
    "split 0": ("_sk1", "_sk0"),
    "tile_m 0": ("64x64x128", "0x64x128"),
    "tile_n 0": ("64x64x128", "64x0x128"),
    "tile_k 0": ("64x64x128", "64x64x0"),
    "unknown out token": ("_B16_", "_XX2_"),
    "fp8 out token": ("_B16_", "_F8_"),
}
GOOD_KERNELS = {
    "a8w4": "flydsl_mxpsh_64x64x128_F8_F4_B16_w0_x0_sk1",
    "a4w8": "flydsl_mxpsh_64x64x128_F4_F8_B16_w0_x0_sk1",
}


def test_kernel_names(m=64, n=512, k=1024):
    """A malformed explicit kernelName raises a ValueError naming it before any
    launch or workspace, a malformed tuned row is skipped for the heuristic tile,
    and an older name without the _sk suffix runs as split 1."""
    from aiter.ops import gemm_op_a8w4 as op
    from aiter.ops.flydsl import mxscale_preshuffle_kernels as mk

    for combo, good in GOOD_KERNELS.items():
        a_fp4 = combo == "a4w8"
        gemm = op.gemm_a4w8_mxfp8 if a_fp4 else op.gemm_a8w4_mxfp8
        pick = (
            mk.pick_a4w8_kernel_name_gfx950
            if a_fp4
            else mk.pick_a8w4_kernel_name_gfx950
        )
        torch.manual_seed(SEED)
        xq, x_scale, wq, w_scale = OPERANDS[combo](m, n, k)
        ref = run_torch(xq, x_scale, wq, w_scale)
        args = op_args(xq, x_scale, wq, w_scale)
        legacy = good.replace("_x0_sk1", "_x0")
        err = checkAllclose(
            ref, gemm(*args, kernelName=legacy).float(), msg=f"{combo} {legacy}: "
        )
        assert err == 0, f"{combo} {legacy}: {err:.2%} off the reference"
        bad_rows = {}
        for i, (label, (old, new)) in enumerate(BAD_KERNEL_FIELDS.items()):
            name = good.replace(old, new, 1)
            assert name != good, label
            try:
                gemm(*args, kernelName=name)
            except ValueError as e:
                assert name in str(e), f"{combo} {label}: {e}"
            else:
                raise AssertionError(f"{combo} {label}: {name} ran")
            bad_rows[(m + 32 * i, n, k)] = name
        with pinned_tuned_tables({combo: bad_rows}):
            for (mm, nn, kk), name in bad_rows.items():
                got = op._mxscale_kernel_name_gfx950(combo, mm, nn, kk)
                assert got == pick(mm, nn, kk), f"{combo}: tuned row {name} not skipped"
    aiter.logger.info(
        "kernel names: malformed names rejected or skipped, legacy names run"
    )


@benchmark()
def test_compiled_out_alias(combo, backend, m=32, n=32, k=256, scales="uint8"):
    """out= keeps aliasing under torch.compile: the GEMM result is the caller's out,
    and an in-place update of it shows in out inside and outside the graph. All-one
    operands and scales: every output element is K, then K + 2. Also the call
    without out, and M = 0, eager and compiled. ``scales`` is the scales' dtype,
    uint8 or e8m0 (float8_e8m0fnu, which Inductor reads only through a view)."""
    from aiter.ops import gemm_op_a8w4 as op

    a_fp4 = combo == "a4w8"
    gemm = op.gemm_a4w8_mxfp8 if a_fp4 else op.gemm_a8w4_mxfp8
    if a_fp4:
        A = torch.full((m, k // 2), 0x22, dtype=torch.uint8)
        B = torch.full((n, k), 0x38, dtype=torch.uint8).view(dtypes.fp8)
    else:
        A = torch.full((m, k), 0x38, dtype=torch.uint8).view(dtypes.fp8)
        B = torch.full((n, k // 2), 0x22, dtype=torch.uint8)
    sa = torch.full(
        ((m + 255) // 256 * 256, (k + 255) // 256 * 8), 127, dtype=torch.uint8
    )
    sb = torch.full(
        ((n + 255) // 256 * 256, (k + 255) // 256 * 8), 127, dtype=torch.uint8
    )
    if scales == "e8m0":
        sa, sb = sa.view(dtypes.fp8_e8m0), sb.view(dtypes.fp8_e8m0)

    def with_out(a, b, sa, sb, out):
        y = gemm(a, b, sa, sb, out=out, a_scale_preshuffled=True)
        y.add_(2)
        return y, out.clone()

    def no_out(a, b, sa, sb):
        return gemm(a, b, sa, sb, a_scale_preshuffled=True) + 2

    def empty_rows(a, b, sa, sb, out):
        return (
            gemm(a, b, sa, sb, out=out, a_scale_preshuffled=True),
            gemm(a, b, sa, sb, a_scale_preshuffled=True),
        )

    torch._dynamo.reset()
    if backend != "eager":
        with_out = torch.compile(with_out, backend=backend, fullgraph=True)
        no_out = torch.compile(no_out, backend=backend, fullgraph=True)
        empty_rows = torch.compile(empty_rows, backend=backend, fullgraph=True)
    out = torch.zeros(m, n, dtype=dtypes.bf16)
    y, inside = with_out(A, B, sa, sb, out)
    want = float(k + 2)
    msg = f"{combo} {backend}"
    assert y.data_ptr() == out.data_ptr(), f"{msg}: the result is not the caller's out"
    for name, t in (("result", y), ("out inside", inside), ("caller's out", out)):
        assert bool((t.float() == want).all()), f"{msg}: {name} is not {want}"
    assert bool((no_out(A, B, sa, sb).float() == want).all()), f"{msg}: no out"
    empty = gemm(A[:0], B, sa, sb, a_scale_preshuffled=True)
    assert empty.shape == (0, n), f"{msg}: M = 0"
    out0 = torch.empty(0, n, dtype=dtypes.bf16)
    y0, new0 = empty_rows(A[:0], B, sa, sb, out0)
    assert y0.data_ptr() == out0.data_ptr(), f"{msg}: M = 0 result is not out"
    assert y0.shape == new0.shape == (0, n), f"{msg}: compiled M = 0"
    return {"gfx": get_gfx_runtime(), "result": y[0, 0].item(), "same storage": True}


def qp_weight(n, k, inputs):
    """A bf16 [N, K] weight: 0.02 * randn, or for ``specials`` that with groups of
    zeros, tiny and huge values, bf16's largest finite value, an Inf and a NaN."""
    torch.manual_seed(SEED)
    w = torch.randn(n, k) * 0.02
    if inputs == "specials":
        w[0, :32] = 0.0
        w[1, :32] = 1e-30
        w[2, :32] *= 1e30
        w[3, 5] = torch.finfo(torch.bfloat16).max
        w[4, 7] = -torch.finfo(torch.bfloat16).max
        w[5, 9] = float("inf")
        w[6, 33] = float("-inf")
        w[7, 40] = float("nan")
        w[8, 64:96] = -6.0
    return w.to(dtypes.bf16)


def qp_reference(w_nk, combo):
    """The existing path: per-1x32 quant of the [N, K] weight, then prepare_*_weight."""
    from aiter.ops import gemm_op_a8w4 as op

    if combo == "a8w4":
        q, s = per_1x32_mx_quant_hip(w_nk, quant_dtype=dtypes.fp4x2)
        return op.prepare_a8w4_weight(q, s, "nt")
    q, s = per_group_quant_hip(
        w_nk, quant_dtype=dtypes.fp8, group_size=32, scale_type=dtypes.fp8_e8m0
    )
    return op.prepare_a4w8_weight(q, s, "nt")


@benchmark()
def test_quant_prepare_weight(n, k, combo, layout, inputs):
    """quant_prepare_{a8w4,a4w8}_weight from a bf16 weight ([N, K] for nt, [K, N] for
    nn) against the existing quant + prepare_*_weight of the same weight: B and
    ScaleB (pad included) byte for byte, and a GEMM through each bitwise equal. Both
    paths are timed per weight; the existing one's nn time includes the transpose to
    [N, K] its quant needs."""
    from aiter.ops import gemm_op_a8w4 as op

    a_fp4 = combo == "a4w8"
    fused = op.quant_prepare_a4w8_weight if a_fp4 else op.quant_prepare_a8w4_weight
    w_nk = qp_weight(n, k, inputs)
    kn = layout[1] == "n"
    w_in = w_nk.t().contiguous() if kn else w_nk
    (b, b_scale), fused_us = run_perftest(fused, w_in, layout)
    if kn:
        (ref_b, ref_scale), ref_us = run_perftest(
            lambda: qp_reference(w_in.t().contiguous(), combo)
        )
    else:
        (ref_b, ref_scale), ref_us = run_perftest(qp_reference, w_nk, combo)
    msg = f"{combo} {layout} {inputs} N={n} K={k}"
    assert b.dtype == ref_b.dtype and b.shape == ref_b.shape, msg
    assert b_scale.dtype == ref_scale.dtype and b_scale.shape == ref_scale.shape, msg
    b_diff = (b.view(torch.uint8) != ref_b.view(torch.uint8)).sum().item()
    s_diff = (b_scale.view(torch.uint8) != ref_scale.view(torch.uint8)).sum().item()
    assert (
        b_diff == 0 and s_diff == 0
    ), f"{msg}: {b_diff} B bytes and {s_diff} scale bytes differ from quant + prepare"
    gemm = op.gemm_a4w8_mxfp8 if a_fp4 else op.gemm_a8w4_mxfp8
    xq, x_scale, _, _ = OPERANDS[combo](QP_GEMM_M, n, k)
    a_scale = shuffle_scale(x_scale.view(dtypes.fp8_e8m0))
    if inputs == "randn":
        got = gemm(xq, b, a_scale, b_scale, a_scale_preshuffled=True)
        want = gemm(xq, ref_b, a_scale, ref_scale, a_scale_preshuffled=True)
        assert torch.equal(got, want), f"{msg}: GEMM output differs"
    codes = n * k // (2 if combo == "a8w4" else 1)
    nbytes = 2 * n * k + codes + b_scale.numel()
    return {
        "gfx": get_gfx_runtime(),
        "fused us": round(fused_us, 2),
        "fused TB/s": round(nbytes / fused_us / 1e6, 2),
        "fused err": (b_diff + s_diff) / (b.numel() + b_scale.numel()),
        "quant+prepare us": round(ref_us, 2),
        "quant+prepare TB/s": round(nbytes / ref_us / 1e6, 2),
    }


def dsv41_shapes():
    """The public op's default shapes: DSV41_DENSE_NK x DSV41_M (66)."""
    return [(m, n, k) for (n, k), m in itertools.product(DSV41_DENSE_NK, DSV41_M)]


def tuned_shapes():
    """The (M, N, K) of this GPU's rows in gemm_a8w4_mxfp8's tuned table (the
    merged table: 1454 DeepSeek-V4.1 rows on a gfx950 with 256 CUs); opt-in with
    -op_shapes tuned, as the whole table takes far longer than a CI file's budget."""
    from aiter.jit.core import AITER_CONFIGS
    from aiter.jit.utils.chip_info import get_cu_num

    try:
        table = pd.read_csv(
            AITER_CONFIGS.AITER_CONFIG_GEMM_A8W4_MXSCALE_BPRESHUFFLE_FILE
        )
    except (OSError, pd.errors.EmptyDataError):
        return []
    table = table[
        (table["gfx"] == get_gfx_runtime()) & (table["cu_num"] == get_cu_num())
    ]
    return list(table[["M", "N", "K"]].itertuples(index=False, name=None))


def _markdown(df):
    try:
        return df.to_markdown(index=False)
    except ImportError:  # DataFrame.to_markdown needs the optional tabulate package
        return df.to_string(index=False)


def main():
    test_tuner_tasks_run_their_generator()
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "FlyDSL a8w4 mxscale GEMM unsupported on %s; skipping", get_gfx_runtime()
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="FlyDSL mxscale preshuffle GEMM, fp8 A x fp4 B (gfx950)",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=dtypes.str2Dtype,
        nargs="*",
        default=[dtypes.bf16],
        help="Output dtype(s), e.g. -d bf16 fp16",
    )
    parser.add_argument(
        "-s",
        "--mnk",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(m, n, k) for (n, k), m in itertools.product(DEFAULT_NK, DEFAULT_M)],
        help="M,N,K shapes of the kernel check, e.g. -s 32,4608,5120",
    )
    parser.add_argument(
        "-mnk_op",
        type=dtypes.str2tuple,
        nargs="*",
        default=None,
        help="""M,N,K shapes of the public gemm_a8w4_mxfp8 check; overrides
        -op_shapes. e.g.: -mnk_op 32,4608,5120 1,32768,1280""",
    )
    parser.add_argument(
        "-op_shapes",
        choices=["dsv41", "tuned"],
        nargs="*",
        default=["dsv41"],
        help="""Shape sets of the public gemm_a8w4_mxfp8 check: dsv41 (the 66
        DeepSeek-V4.1-Flash dense shapes, default) and / or tuned (every row of
        this GPU in the merged tuned table).""",
    )
    parser.add_argument(
        "-mnk_a4w8",
        type=dtypes.str2tuple,
        nargs="*",
        default=A4W8_MNK,
        help="M,N,K shapes of the a4w8 kernel and public-op checks",
    )
    parser.add_argument(
        "--combos",
        choices=list(COMBO_DTYPES),
        nargs="*",
        default=list(COMBO_DTYPES),
        help="Combos of the placement and layout checks",
    )
    parser.add_argument(
        "--layouts",
        choices=LAYOUTS,
        nargs="*",
        default=LAYOUTS,
        help="DeepGEMM layouts of the layout check",
    )
    parser.add_argument(
        "--scale_layouts",
        choices=SCALE_LAYOUTS,
        nargs="*",
        default=SCALE_LAYOUTS,
        help="Activation-scale layouts of the layout check",
    )
    parser.add_argument(
        "--qp_layouts",
        choices=LAYOUTS,
        nargs="*",
        default=QP_LAYOUTS,
        help="Weight layouts of the quant_prepare_*_weight check",
    )
    parser.add_argument(
        "--qp_inputs",
        choices=QP_INPUTS,
        nargs="*",
        default=QP_INPUTS,
        help="Weight inputs of the quant_prepare_*_weight check",
    )
    args = parser.parse_args()
    shape_sets = {"dsv41": dsv41_shapes, "tuned": tuned_shapes}
    op_shapes = args.mnk_op or [
        mnk for name in args.op_shapes for mnk in shape_sets[name]()
    ]

    for dtype in args.dtype:
        df = pd.DataFrame(
            [test_gemm_a8w4_mxscale(m, n, k, dtype) for m, n, k in args.mnk]
        )
        aiter.logger.info("gemm a8w4 mxscale summary (markdown):\n%s", _markdown(df))
        df = pd.DataFrame(
            [test_gemm_a8w4_mxfp8(m, n, k, dtype) for m, n, k in op_shapes]
        )
        aiter.logger.info("gemm_a8w4_mxfp8 summary (markdown):\n%s", _markdown(df))
        df = pd.DataFrame(
            [test_gemm_a4w8_mxscale(m, n, k, dtype) for m, n, k in args.mnk_a4w8]
        )
        aiter.logger.info("gemm a4w8 mxscale summary (markdown):\n%s", _markdown(df))
        df = pd.DataFrame(
            [test_gemm_a4w8_mxfp8(m, n, k, dtype) for m, n, k in args.mnk_a4w8]
        )
        aiter.logger.info("gemm_a4w8_mxfp8 summary (markdown):\n%s", _markdown(df))
    df = pd.DataFrame(
        [
            test_scale_placement(m, n, k, combo)
            for combo, (m, n, k) in itertools.product(args.combos, PLACEMENT_MNK)
        ]
    )
    aiter.logger.info("scale placement summary (markdown):\n%s", _markdown(df))
    df = pd.DataFrame(
        [
            test_gemm_mxscale_layout(m, n, k, combo, layout, scale)
            for (m, n, k), combo, layout, scale in itertools.product(
                LAYOUT_MNK, args.combos, args.layouts, args.scale_layouts
            )
        ]
    )
    # B is always prepare_*_weight's; "plain" / "preshuffled" names ScaleA's form only.
    if not df.empty:
        df = df.rename(columns={"scale": "ScaleA"})
        df.insert(df.columns.get_loc("layout") + 1, "B", "prepared")
    aiter.logger.info(
        "layout summary, prepared B, ScaleA plain or preshuffled (markdown):\n%s",
        _markdown(df),
    )
    df = pd.DataFrame(
        [
            test_gemm_mxscale_plain(m, n, k, combo, layout, scales)
            for (m, n, k), combo, layout, scales in itertools.product(
                PLAIN_MNK, args.combos, args.layouts, PLAIN_SCALES
            )
        ]
    )
    aiter.logger.info(
        "plain layout summary, plain B and scales read in place (markdown):\n%s",
        _markdown(df),
    )
    df = pd.DataFrame(
        [
            test_gemm_mxscale_plain_edges(m, n, k, combo, layout, variant)
            for (m, n, k), combo, layout, variant in itertools.product(
                PLAIN_EDGE_MNK, args.combos, args.layouts, PLAIN_VARIANTS
            )
            if plain_variant_ok(combo, layout, m, variant)
        ]
    )
    aiter.logger.info(
        "plain layout short K / ragged M / kernel knob summary (markdown):\n%s",
        _markdown(df),
    )
    df = pd.DataFrame(
        [
            test_plain_training_cost(workload, layout, m, n, k, combo)
            for (workload, layout, (m, n, k)), combo in itertools.product(
                TRAINING_CASES, args.combos
            )
        ]
    )
    aiter.logger.info(
        "training GEMM cost from quantized operands, hot-cache times, effective "
        "bandwidth (markdown):\n%s",
        _markdown(df),
    )
    qp_cases = [
        (n, k, combo, layout, inputs)
        for inputs, combo, layout in itertools.product(
            args.qp_inputs, args.combos, args.qp_layouts
        )
        for n, k in (DSV41_DENSE_NK if inputs == "randn" else QP_SPECIALS_NK)
    ]
    df = pd.DataFrame([test_quant_prepare_weight(*case) for case in qp_cases])
    aiter.logger.info("quant_prepare_*_weight summary (markdown):\n%s", _markdown(df))
    with pinned_tuned_tables():
        df = pd.DataFrame([test_tuned_dispatch(*case) for case in TUNED_DISPATCH_CASES])
    aiter.logger.info("tuned dispatch summary (markdown):\n%s", _markdown(df))
    test_rejected_inputs()
    test_catalog_ids()
    test_prepare_rejects_bad_scales()
    test_kernel_names()
    df = pd.DataFrame(
        [
            test_compiled_out_alias(combo, backend, scales=scales)
            for combo, backend, scales in itertools.product(
                args.combos, ["eager", "aot_eager", "inductor"], ["uint8", "e8m0"]
            )
        ]
    )
    aiter.logger.info("compiled out= alias summary (markdown):\n%s", _markdown(df))


if __name__ == "__main__":
    main()
