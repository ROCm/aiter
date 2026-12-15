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

Usage:
    python3 op_tests/test_gemm_a8w4_mxscale_preshuffle.py
    python3 op_tests/test_gemm_a8w4_mxscale_preshuffle.py -s 32,4608,5120
    python3 op_tests/test_gemm_a8w4_mxscale_preshuffle.py -op_shapes tuned
    python3 op_tests/test_gemm_a8w4_mxscale_preshuffle.py --combos a4w8 --layouts tn
"""

import argparse
import itertools

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.quant import per_group_quant_hip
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
    from aiter.ops.gemm_op_a8w4 import (
        _a8w4_mxscale_kernel_name_gfx950,
        gemm_a8w4_mxfp8,
    )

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
        "kernel": _a8w4_mxscale_kernel_name_gfx950(m, n, k),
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
    from aiter.ops.gemm_op_a8w4 import (
        _a4w8_mxscale_kernel_name_gfx950,
        gemm_a4w8_mxfp8,
    )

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
        "kernel": _a4w8_mxscale_kernel_name_gfx950(m, n, k),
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
    along M / N, built here independently of the op. Graded as the nt cases."""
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
    a_bytes, b_bytes = (m * k // 2, n * k) if a_fp4 else (m * k, n * k // 2)
    nbytes = a_bytes + b_bytes + m * n * got.element_size()
    return {
        "gfx": get_gfx_runtime(),
        "us": round(us, 2),
        "TFLOPS": round(2 * m * n * k / us / 1e6, 1),
        "TB/s": round(nbytes / us / 1e6, 2),
        "err": err,
    }


def dsv41_shapes():
    """The public op's default shapes: DSV41_DENSE_NK x DSV41_M (66)."""
    return [(m, n, k) for (n, k), m in itertools.product(DSV41_DENSE_NK, DSV41_M)]


def tuned_shapes():
    """The (M, N, K) of this GPU's rows in gemm_a8w4_mxfp8's tuned table (the
    merged table: 1738 DeepSeek-V4.1 rows on a gfx950 with 256 CUs); opt-in with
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
    aiter.logger.info("layout summary (markdown):\n%s", _markdown(df))


if __name__ == "__main__":
    main()
