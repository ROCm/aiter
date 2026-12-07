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


# gfx1250 decode kernel checks: ragged, one-tile and multi-tile M.
DECODE_MNK = [(1, 6144, 2048), (8, 6144, 2048), (33, 6144, 2048), (128, 6144, 2048)]
DECODE_MNK += [(8, 2304, 6144), (24, 6144, 3072), (72, 6144, 6144)]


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


def summarize(title, rows):
    aiter.logger.info(f"{title} summary:\n{pd.DataFrame(rows).to_markdown()}")


def test_gfx1250_bmm_row_dispatch(m=16, n=32, k=128):
    """gfx1250: a batched, streaming or decode row runs the B = 1 batched runner;
    preshuffled A scales, and fp16 output on a decode row, take the direct kernel
    instead, and so do preshuffled A scales on a 256x384 compute row (it reads
    row-major A scales only). CPU only (mocked launches)."""
    from aiter.ops import gemm_op_a8w8 as op
    from aiter.ops.flydsl import batched_gemm_a8w8 as bmm
    from aiter.ops.flydsl import mxfp8_bpreshuffle_gemm_gfx1250 as direct

    names = (
        "flydsl_bmm_mxfp8_32_wmma_t16x32x128_mw1_nw2_nb2_sk1_cm1_cn1",
        "flydsl_mxfp8_32_bpreshuffle_stream_t16x16_wn1_wk4_sk1_d4",
        "flydsl_mxfp8_32_bpreshuffle_decode_t16_nb2_ks1_kw1_wn1_d1",
        "flydsl_mxfp8_32_bpreshuffle_skdec_t16_c1_q2_w4_d1",
        "flydsl_mxfp8_32_bpreshuffle_fullm_t64_ks1_cn1_nb2_wn1_wk4_d1",
    )
    wide_name = (
        "flydsl_mxfp8_32_bpreshuffle_compute_wmma_t256x384x128_mw2_nw2_nb3_sk1_cm4_cn4"
    )
    x, w = (torch.empty((r, k), dtype=torch.uint8, device="cpu") for r in (m, n))
    xs, ws = (
        torch.empty((r, k // 32), dtype=torch.uint8, device="cpu") for r in (m, n)
    )
    calls = []

    def run_bmm(xq, wq, x_scale, w_scale, out, kernel_name=None, **_kwargs):
        calls.append(("bmm", tuple(xq.shape), kernel_name))
        return out

    def run_direct(*args, **kwargs):
        calls.append(("direct", kwargs["a_scale_preshuffled"], args[5]))
        return args[4]

    def row(name):
        return mock.patch.object(
            op, "_get_mxfp8_bpreshuffle_config", return_value=("flydsl", name, 1)
        )

    gemm = op.gemm_a8w8_mxfp8_bpreshuffle.__wrapped__
    with (
        mock.patch.object(op, "get_gfx", return_value="gfx1250"),
        mock.patch.object(op, "_mxfp8_32_fallback_kernel_name", return_value="dk"),
        mock.patch.object(bmm, "run_bmm_a8w8_mxfp8", run_bmm),
        mock.patch.object(
            direct, "run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250", run_direct
        ),
    ):
        for name in names:
            with row(name):
                assert gemm(x, w, xs, ws, dtype=dtypes.bf16).shape == (m, n)
        with row(names[0]):
            gemm(x, w, xs, ws, dtype=dtypes.bf16, a_scale_preshuffled=True)
        with row(names[2]):
            gemm(x, w, xs, ws, dtype=dtypes.fp16)
        with row(wide_name):
            gemm(x, w, xs, ws, dtype=dtypes.bf16, a_scale_preshuffled=True)
    assert calls == [("bmm", (m, 1, k), name) for name in names] + [
        ("direct", True, "dk_aspre"),
        ("direct", False, "dk"),
        ("direct", True, "dk_aspre"),
    ], calls
    aiter.logger.info("gfx1250 B=1 runner row dispatch: OK")
    # A tuned name with a k pipe (DSV4 M=32 N=7168 K=16384) takes the
    # preshuffled-A-scale option where the name grammar puts it.
    from aiter.ops.flydsl.mxfp8_bpreshuffle_gemm_gfx1250 import (
        mxfp8_32_with_a_scale_preshuffled,
        parse_mxfp8_32_wmma_kernel_name,
    )

    for base in (
        "flydsl_mxfp8_32_bpreshuffle_wmma_t32x32x1024_mw2_nw2_nb4_sk1_cm1_cn1_pd2",
        "flydsl_mxfp8_32_bpreshuffle_wmma_t32x32x1024_mw2_nw2_nb4_sk1_cm1_cn1",
    ):
        name = mxfp8_32_with_a_scale_preshuffled(base)
        cfg = parse_mxfp8_32_wmma_kernel_name(name)
        assert cfg is not None and cfg["a_scale_preshuffled"], name
        assert cfg["k_pipe"] == parse_mxfp8_32_wmma_kernel_name(base)["k_pipe"]
        assert mxfp8_32_with_a_scale_preshuffled(name) == name


@benchmark()
def test_gfx1250_decode_kernels(m, n, k, dtype=dtypes.bf16):
    """Every decode, balanced decode and full-M kernel the gfx1250 tuner offers
    for the shape, launched as a tuned row launches it (the B = 1 batched runner),
    against the fp32 reference; rows past M must stay unwritten."""
    from aiter.ops.flydsl.batched_gemm_a8w8 import run_bmm_a8w8_mxfp8
    from aiter.ops.flydsl.mxfp8_decode_gemm_gfx1250 import (
        mxfp8_32_decode_candidates,
        mxfp8_32_fullm_candidates,
        mxfp8_32_skdec_candidates,
    )

    names = mxfp8_32_decode_candidates(m, n, k) + mxfp8_32_skdec_candidates(m, n, k)
    names += mxfp8_32_fullm_candidates(m, n, k)
    assert names, f"no decode kernel for M={m} N={n} K={k}"
    x = torch.randn(m, k, dtype=dtypes.bf16)
    weight = (torch.randn(n, k) * 0.02).to(dtypes.fp8)
    w_scale = torch.randint(122, 127, (n, k // 32), dtype=torch.uint8)
    w_scale = w_scale.view(dtypes.fp8_e8m0)
    xq, x_scale = per_group_quant_hip(
        x, quant_dtype=dtypes.fp8, group_size=32, scale_type=dtypes.fp8_e8m0
    )
    ref = run_torch(xq, x_scale, weight, w_scale, (1, 32))
    w_sh = shuffle_weight(weight, layout=(16, 16)).view(1, n, k)
    ws_sh = shuffle_mxfp8_bpreshuffle_scale(w_scale).view(1, n, k // 32)
    best = (float("inf"), None)
    max_err = 0.0
    for name in names:
        buf = torch.full((m + 7, n), -3.0, dtype=dtype)
        _, us = run_perftest(
            run_bmm_a8w8_mxfp8,
            xq.view(m, 1, k),
            w_sh,
            x_scale.view(m, 1, k // 32),
            ws_sh,
            buf[:m].view(m, 1, n),
            kernel_name=name,
        )
        assert torch.all(buf[m:] == -3.0), f"{name}: rows past M written"
        err = checkAllclose(ref, buf[:m].float(), msg=f"{name} M={m}: ")
        assert err <= 0.05, f"{name} M={m}: {err:.2%} of outputs mismatch"
        max_err = max(max_err, err)
        best = min(best, (us, name))
    return {
        "candidates": len(names),
        "best us": round(best[0], 2),
        "max err": max_err,
        "best kernelName": best[1],
    }


def test_gfx1250_tuned_rows_launchable():
    """Every 1x32 row of this arch in the two tuned tables names a kernel that
    launches at the row's own M (the blockscale entry runs its rows unchecked)."""
    if get_gfx() != "gfx1250":
        return
    from aiter.ops.gemm_op_a8w8 import _mxfp8_32_tuned_name_launchable
    from aiter.ops.gemm_op_common import with_mxscale_w_scale_block

    bad, count = [], 0
    for path, default in (
        (AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_MXFP8_BPRESHUFFLE_FILE, "1x32"),
        (
            AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE_FILE,
            "128x128",
        ),
    ):
        table = with_mxscale_w_scale_block(pd.read_csv(path), path, default)
        table = table[(table["gfx"] == get_gfx()) & (table["w_scale_block"] == "1x32")]
        for m, n, k, name in table[["M", "N", "K", "kernelName"]].itertuples(
            index=False
        ):
            count += 1
            if not _mxfp8_32_tuned_name_launchable(name, m, n, k):
                bad.append((m, n, k, name))
    assert not bad, f"{len(bad)} of {count} tuned rows cannot launch: {bad[:5]}"
    aiter.logger.info(f"gfx1250 tuned 1x32 rows launchable: {count}")


def tuned_shapes():
    table = pd.read_csv(AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_MXFP8_BPRESHUFFLE_FILE)
    table = table[(table["gfx"] == get_gfx()) & (table["cu_num"] == get_cu_num())]
    shapes = list(table[["M", "N", "K"]].itertuples(index=False, name=None))
    if not shapes and get_gfx() == "gfx950":
        return DEFAULT_MNK_GFX950  # not tuned on this machine yet
    return shapes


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
    test_gfx1250_bmm_row_dispatch()
    if get_gfx() not in ("gfx950", "gfx1250"):
        print(f"skip: gfx950 / gfx1250 only, got {get_gfx()}")
    else:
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
    if get_gfx() == "gfx1250":
        test_gfx1250_tuned_rows_launchable()
        from aiter.ops.flydsl.mxfp8_decode_gemm_gfx1250 import (
            mxfp8_32_decode_candidates,
        )

        decode = [s for s in args.mnk or DECODE_MNK if mxfp8_32_decode_candidates(*s)]
        df = pd.DataFrame([test_gfx1250_decode_kernels(*mnk) for mnk in decode])
        aiter.logger.info(f"gfx1250 decode kernels:\n{df.to_markdown()}")
