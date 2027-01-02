# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import contextlib
import functools
import hashlib
import importlib.util
import inspect
import json
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest import mock

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.core import AITER_ASM_DIR, AITER_CONFIGS, AITER_ROOT_DIR
from aiter.jit.utils.chip_info import get_cu_num
from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx
from aiter.ops.gemm_op_a4w4 import (
    _A4W4_PRESHUFFLE_PREFIXES,
    _FLYDSL_AVAILABLE,
    gemm_a4w4,
)
from aiter.ops.shuffle import shuffle_mxfp8fp4_scale, shuffle_weight
from aiter.test_common import (
    assertAllclose,
    benchmark,
    checkAllclose,
    perftest,
    run_perftest,
)
from aiter.utility import fp4_utils
from aiter.utility.cuda_graph import capture

torch.set_default_device("cuda")
torch.set_printoptions(sci_mode=False)
SCALE_GROUP_SIZE = 32
SUPPORTED_GFX = ["gfx950", "gfx1250"]
# gfx1250 M the tuned table lacks, with whether the kernel each must reach is the compute
# one (every tuned compute row fills whole M tiles). 1 is below the smallest row; 17 and 257
# leave a partial M tile of a general kernel, 2049 one of the compute kernel. 129 and 255 are
# below the 256-row compute tile of N=36864 and reach it through the padded M, as one partial
# tile. Together they reach the masked-M stores and partial-tile cluster reduction of both
# kernel families. The last three leave 19 / 33 / 19 M tiles on compute kernels with cluster_m
# 2 / 4 / 2: cluster_m shrinks to the largest power-of-two divisor of the tile count (1 / 1 / 1).
OFF_GRID_SHAPES = {
    (1, 7168, 16384): False,
    (17, 7168, 16384): False,
    (257, 7168, 16384): False,
    (2049, 7168, 16384): True,
    (129, 36864, 7168): True,
    (255, 36864, 7168): True,
    (4609, 3584, 7168): True,
    (8321, 3584, 7168): True,
    (4609, 7168, 3584): True,
}
# (M, N, K, kernelName, other kernelName): two compute kernels that do not fit the instruction cache
# together. Each prefetches its own code, so it must run as fast right after the other as back to back:
# alternating vs back to back is 0.94-1.06 with the prefetch and 1.5-2.2 without. One launch holds three
# kernels, picked by the K-tiles left after the full revolutions (0, 2 or any count); the K below leave
# 0, 2 and 3. Other K add a data-side cost of up to 1.2 that the prefetch does not touch.
SWITCH_CASES = tuple(
    (
        4096,
        3584,
        k,
        "flydsl_a4w4_bpreshuffle_compute_wmma_t256x256x256_mw2_nw2_nb4_sk1_cm2_cn2",
        "flydsl_a4w4_bpreshuffle_compute_wmma_t256x256x256_mw2_nw2_nb4_sk1_cm4_cn2",
    )
    for k in (7168, 3584, 7936)
)
SWITCH_RATIO_MAX = 1.15
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 1000)
pd.set_option("display.max_colwidth", 30)


def run_torch(x, w, x_scales, w_scales, dtype):
    m, _k = x.shape
    n, _k = w.shape
    # First convert the x and w inputs to f32.
    x_f32 = fp4_utils.mxfp4_to_f32(x)
    w_f32 = fp4_utils.mxfp4_to_f32(w)
    # Next convert the e8m0 scales to f32.
    x_scales = x_scales[:m]
    x_scales = x_scales.repeat_interleave(SCALE_GROUP_SIZE, dim=1)
    x_scales_f32 = fp4_utils.e8m0_to_f32(x_scales)
    x_f32 = x_f32 * x_scales_f32
    w_scales = w_scales[:n]
    w_scales = w_scales.repeat_interleave(SCALE_GROUP_SIZE, dim=1)
    w_scales_f32 = fp4_utils.e8m0_to_f32(w_scales)
    w_f32 = w_f32 * w_scales_f32
    return torch.mm(x_f32, w_f32.T).to(dtype)[:m, :n]


@perftest()
def run_gemm_ck(x, weight, x_scale, w_scale, out):
    return aiter.gemm_a4w4_blockscale(x, weight, x_scale, w_scale, out)


@perftest()
def run_triton(x, w, x_scales, w_scales, out, dtype=dtypes.bf16):
    from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import gemm_afp4wfp4

    gemm_afp4wfp4(x, w, x_scales, w_scales, dtype, out)
    return out


@perftest()
def run_gemm_asm(
    x,
    weightshuffle,
    x_scale,
    w_scale,
    out,
    kernelName="",
    bias=None,
    dtype=dtypes.bf16,
    bpreshuffle=True,
    log2_k_split=None,
):
    # if log2_k_split is not None and log2_k_split > 0:
    #     out_reset = torch.zeros(
    #         (out.shape[0] + 31) // 32 * 32, out.shape[1], dtype=dtype
    #     )
    #     out = out_reset

    aiter.gemm_a4w4_asm(
        x,
        weightshuffle,
        x_scale,
        w_scale,
        out,
        kernelName,
        bias,
        bpreshuffle=bpreshuffle,
        log2_k_split=log2_k_split,
    )
    return out


PS_KERNEL = "_ZN5aiter45f4gemm_bf16_per1x32Fp4_BpreShuffle_256x256_psE"


def ps_supported(x, w, x_scales, w_scales, out, tile=256):
    # mirrors ps_supported() in csrc/py_itfs_cu/asm_gemm_a4w4.cu (B preshuffled, no bias term)
    M, N, K = x.shape[0], w.shape[0], x.shape[1] * 2
    return (
        K % 64 == 0
        and N % 16 == 0
        and x.stride(0) % 16 == 0
        and w.stride(0) * 2 == K
        and x_scales.shape[0] >= (M + tile - 1) // tile * tile
        and w_scales.shape[0] >= (N + tile - 1) // tile * tile
        and M * x.stride(0) < 2**32
        and N * w.stride(0) < 2**32
        and tile * out.stride(0) * 2 < 2**31
    )


def quantize(dtype, M, N, K):
    quant_func = aiter.get_triton_quant(aiter.QuantType.per_1x32)
    x = torch.randn((M, K), dtype=dtype)
    w = torch.randn((N, K), dtype=dtype)
    _, x_scales = quant_func(x, shuffle=False)
    _, w_scales = quant_func(w, shuffle=False)
    x, x_scales_shuffle = quant_func(x, shuffle=True)
    w, w_scales_shuffle = quant_func(w, shuffle=True)
    wshuffle = shuffle_weight(w, layout=(16, 16))
    x_scales = x_scales.view(torch.uint8)
    w_scales = w_scales.view(torch.uint8)
    a = run_torch(x, w, x_scales, w_scales, dtype)
    return a, x, wshuffle, x_scales_shuffle, w_scales_shuffle


def _gfx1250_operands(dtype, M, N, K):
    """The operands of gemm_a4w4 as ATOM calls it on gfx1250: the weight and the
    activation scale in the 32x4 layout, the activation quantized straight into it.
    Returns xq, xs, wq, ws and the torch reference."""
    quant = aiter.get_hip_quant(aiter.QuantType.per_1x32)
    x = torch.randn((M, K), dtype=dtype)
    w = torch.randn((N, K), dtype=dtype)
    # The row-major quant is the reference operand; every layout below holds these bytes.
    xq_raw, xs_raw = quant(x, quant_dtype=dtypes.fp4x2, shuffle=False)
    wq_raw, ws_raw = quant(w, quant_dtype=dtypes.fp4x2, shuffle=False)
    ref = run_torch(
        xq_raw, wq_raw, xs_raw.view(torch.uint8), ws_raw.view(torch.uint8), dtype
    )

    wq = shuffle_weight(wq_raw, layout=(16, 16))
    ws = shuffle_mxfp8fp4_scale(ws_raw)
    xq, xs = quant(x, quant_dtype=dtypes.fp4x2, scale_layout_m32k4=True)
    return xq, xs, wq, ws, ref


def _test_gemm_gfx1250(dtype, M, N, K):
    """gemm_a4w4 as ATOM calls it on gfx1250. ``tuned`` is the public op, so it runs
    the backend the tuned CSV (or the FlyDSL fallback) picks for this shape."""
    from aiter.ops.gemm_op_a4w4 import _a4w4_mxscale_config, gemm_mxfp4_asm

    xq, xs, wq, ws, ref = _gfx1250_operands(dtype, M, N, K)
    candidates = {
        "tuned": lambda: gemm_a4w4(xq, wq, xs, ws, dtype=dtype),
        "asm": lambda: gemm_mxfp4_asm(xq, wq, xs, ws, dtype=dtype, a_preshuffle=False),
    }
    config = _a4w4_mxscale_config(M, N, K) or ("asm", "")
    # An asm pick, or the other kernel family, would hide the coverage an off-grid M is for.
    # Without FlyDSL there is no family to check: both candidates still verify ASM.
    want_compute = OFF_GRID_SHAPES.get((M, N, K))
    if want_compute is not None and _FLYDSL_AVAILABLE:
        # Importing aiter.ops.flydsl needs flydsl itself, so only a FlyDSL run may import it.
        from aiter.ops.flydsl.a4w4_mxscale_bpreshuffle_gemm_gfx1250 import (
            parse_a4w4_kernel_name,
        )

        kernel = parse_a4w4_kernel_name(config[1]) if config[0] == "flydsl" else None
        assert kernel and kernel["compute_bound"] == want_compute, (
            f"M={M} N={N} K={K}: expected a FlyDSL "
            f"{'compute' if want_compute else 'general'} kernel, got {config[1] or 'asm'}"
        )
    ret = {
        "gfx": get_gfx(),
        "tuned kernel": config[1] if config[0] == "flydsl" else "asm",
    }
    for name, fn in candidates.items():
        out, us = run_perftest(fn)
        err = assertAllclose(
            ref, out, msg=f"{name}: a4w4 M={M} N={N} K={K}", catastrophic_check=True
        )
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = M * N * K * 2 / us / 1e6
        ret[f"{name} TB/s"] = (
            (xq.nbytes + wq.nbytes + xs.nbytes + ws.nbytes + out.nbytes) / us / 1e6
        )
        ret[f"{name} err"] = err
    return ret


@benchmark()
def test_gemm(dtype, M, N, K):
    if get_gfx() == "gfx1250":
        return _test_gemm_gfx1250(dtype, M, N, K)
    ret = {}
    quant_func = aiter.get_triton_quant(aiter.QuantType.per_1x32)
    x = torch.randn((M, K), dtype=dtype)
    w = torch.randn((N, K), dtype=dtype)
    _, x_scales = quant_func(x, shuffle=False)
    _, w_scales = quant_func(w, shuffle=False)
    x, x_scales_shuffle = quant_func(x, shuffle=True)
    w, w_scales_shuffle = quant_func(w, shuffle=True)
    wshuffle = shuffle_weight(w, layout=(16, 16))
    x_scales = x_scales.view(torch.uint8)
    w_scales = w_scales.view(torch.uint8)
    a = run_torch(x, w, x_scales, w_scales, dtype)
    from aiter.ops.gemm_op_a4w4 import _a4w4_fallback_config, get_GEMM_config

    out_shape = ((M + 31) // 32 * 32, N)
    candidates = {
        "tuned": lambda: gemm_a4w4(
            x, wshuffle, x_scales_shuffle, w_scales_shuffle, dtype=dtype
        ),
    }
    config = get_GEMM_config(M, N, K)
    ret = {
        "gfx": get_gfx(),
        "configured kernel": config["kernelName"] if config else "asm",
    }
    if config and str(config["kernelName"]).startswith(("triton_", "flydsl_")):
        fallback = _a4w4_fallback_config(config)
        if fallback["kernelName"] and not fallback["kernelName"].startswith("_ZN"):
            candidates["baseline"] = lambda: aiter.gemm_a4w4_blockscale(
                x,
                wshuffle,
                x_scales_shuffle,
                w_scales_shuffle,
                torch.empty(out_shape, dtype=dtype, device=x.device),
                kernelName=fallback["kernelName"],
                splitK=fallback["splitK"],
            )[:M]
        else:
            candidates["baseline"] = lambda: aiter.gemm_a4w4_asm(
                x,
                wshuffle,
                x_scales_shuffle,
                w_scales_shuffle,
                torch.empty(out_shape, dtype=dtype, device=x.device),
                fallback["kernelName"],
                bpreshuffle=True,
                log2_k_split=fallback["splitK"],
            )[:M]
    for name, fn in candidates.items():
        result, us = run_perftest(fn)
        err = checkAllclose(
            a.float(), result.float(), msg=f"{name}: a4w4", catastrophic_check=True
        )
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = M * N * K * 2 / us / 1e6
        ret[f"{name} TB/s"] = (
            (
                x.nbytes
                + w.nbytes
                + x_scales_shuffle.nbytes
                + w_scales_shuffle.nbytes
                + result.nbytes
            )
            / us
            / 1e6
        )
        ret[f"{name} err"] = err

    out = torch.empty((M + 31) // 32 * 32, N, dtype=dtype)
    if ps_supported(x, wshuffle, x_scales_shuffle, w_scales_shuffle, out):
        d, us = run_gemm_asm(
            x, wshuffle, x_scales_shuffle, w_scales_shuffle, out, PS_KERNEL
        )
        err = checkAllclose(a, d[:M], msg="asm 256x256 ps", catastrophic_check=True)
        ret["us 256x256_ps"] = us
        ret["err 256x256_ps"] = err
        # a bias with beta 0 adds nothing
        bias = torch.randn(M, N, dtype=dtypes.fp32)
        d, _ = run_gemm_asm(
            x, wshuffle, x_scales_shuffle, w_scales_shuffle, out, PS_KERNEL, bias
        )
        ret["err 256x256_ps bias"] = checkAllclose(
            a, d[:M], msg="asm 256x256 ps, bias, beta 0", catastrophic_check=True
        )

    return ret


def _asm_f4_kernels():
    """Rows of this arch's asm kernel table, the table the launcher reads,
    that take preshuffled B and are not persistent (ps=0)."""
    path = os.path.join(
        AITER_ASM_DIR, get_gfx(), "f4gemm", "f4gemm_bf16_per1x32Fp4.csv"
    )
    if not os.path.isfile(path):
        return []
    table = pd.read_csv(path, comment="#")
    rows = table[(table["bpreshuffle"] == 1) & (table["ps"] == 0)]
    return list(rows.itertuples(index=False))


def _quant_rows(rows, k, chunk=65536):
    """Random MXFP4 rows, quantized in chunks so no bf16 copy of the whole
    tensor is needed. Returns data, plain scales and shuffled scales."""
    quant_func = aiter.get_triton_quant(aiter.QuantType.per_1x32)
    q, s, s_sh = [], [], []
    for r0 in range(0, rows, chunk):
        t = torch.randn((min(chunk, rows - r0), k), dtype=dtypes.bf16)
        _, scales = quant_func(t, shuffle=False)
        tq, scales_sh = quant_func(t, shuffle=True)
        q.append(tq)
        s.append(scales.view(torch.uint8)[: t.shape[0]])
        s_sh.append(scales_sh[: t.shape[0]])
    return torch.cat(q), torch.cat(s), torch.cat(s_sh)


def _check_asm_f4_exact(
    x, w, x_scales, w_scales, x_scales_sh, w_scales_sh, out, name, case
):
    """Run one asm kernel by name; every element of out must match the
    reference."""
    out.fill_(float("nan"))
    wshuffle = shuffle_weight(w, layout=(16, 16))
    aiter.gemm_a4w4_asm(
        x, wshuffle, x_scales_sh, w_scales_sh, out, name, log2_k_split=0
    )
    m, n = out.shape
    rb = max(1, (1 << 28) // max(n, x.shape[1] * 2))
    bad = 0
    for r0 in range(0, m, rb):
        rows = slice(r0, r0 + rb)
        ref = run_torch(x[rows], w, x_scales[rows], w_scales, dtypes.bf16).float()
        got = out[rows].float()
        bad += int((~torch.isclose(got, ref, rtol=1e-2, atol=1e-2)).sum())
    assert bad == 0, f"a4w4 asm {name} {case}: {bad} of {m * n} elements wrong"
    aiter.logger.info(f"a4w4 asm {name} {case}: exact")


def check_asm_4gib_operands():
    """A or out of 4 GiB or more must be exact, for every kernel that
    _asm_f4_kernels() selects.

    Each operand's buffer descriptor holds a 32-bit size; the kernels give
    every tile its own 64-bit base.
    """
    kernels = _asm_f4_kernels()
    for operand, m, n, k in (
        ("out", 20192, 106496, 512),
        ("A", (1 << 33) // 8192 + 256, 512, 8192),
    ):
        x, x_scales, x_scales_sh = _quant_rows(m, k)
        w, w_scales, w_scales_sh = _quant_rows(n, k)
        out = torch.empty((m, n), dtype=dtypes.bf16)
        case = f"{operand} > 4 GiB {(m, n, k)}"
        for kn in kernels:
            _check_asm_f4_exact(
                x,
                w,
                x_scales,
                w_scales,
                x_scales_sh,
                w_scales_sh,
                out,
                kn.knl_name,
                case,
            )
        del x, w, out


def check_asm_last_tile_at_allocation_end():
    """A ends an allocation and the last M tile has 1 row, at small K.

    The kernels lower each tile's descriptor size by a fixed step per K step
    they prefetch, also past the end of K; it must stop at zero there. If it
    wrapped, those prefetches would read past the end of A, which faults
    (aborting the process) when A ends the allocation.
    """
    # A fresh 64 MiB block is a whole caching-allocator segment, so the memory
    # after it is normally unmapped; empty the cache so it is not cut from a
    # larger one.
    quant_func = aiter.get_triton_quant(aiter.QuantType.per_1x32)
    torch.cuda.empty_cache()
    buf = torch.empty(64 << 20, dtype=torch.uint8)
    n = 512
    for kn in _asm_f4_kernels():
        m = kn.tile_M + 1
        for k in (256, 512):
            xb = torch.randn((m, k), dtype=dtypes.bf16)
            wb = torch.randn((n, k), dtype=dtypes.bf16)
            x, x_scales_sh = quant_func(xb, shuffle=True)
            w, w_scales_sh = quant_func(wb, shuffle=True)
            x_scales = quant_func(xb, shuffle=False)[1].view(torch.uint8)
            w_scales = quant_func(wb, shuffle=False)[1].view(torch.uint8)
            nbytes = x.numel() * x.element_size()
            xa = buf[buf.numel() - nbytes :].view(x.dtype).view(x.shape)
            xa.copy_(x)
            out = torch.empty((m, n), dtype=dtypes.bf16)
            case = f"A at allocation end {(m, n, k)}"
            _check_asm_f4_exact(
                xa,
                w,
                x_scales,
                w_scales,
                x_scales_sh,
                w_scales_sh,
                out,
                kn.knl_name,
                case,
            )


@benchmark()
def test_gemm_splitk(dtype, M, N, K, log2_k_split):
    ret = {}
    a, x, wshuffle, x_scales_shuffle, w_scales_shuffle = quantize(dtype, M, N, K)
    for name in ["_ZN5aiter42f4gemm_bf16_per1x32Fp4_BpreShuffle_256x256E", PS_KERNEL]:
        tag = "256x256_ps" if name == PS_KERNEL else "256x256"
        out = torch.empty((M + 31) // 32 * 32, N, dtype=dtype)
        d, us = run_gemm_asm(
            x,
            wshuffle,
            x_scales_shuffle,
            w_scales_shuffle,
            out,
            name,
            log2_k_split=log2_k_split,
        )
        err = checkAllclose(
            a,
            d[:M],
            msg=f"asm {tag} log2_k_split={log2_k_split}",
            catastrophic_check=True,
        )
        ret[f"us {tag}"] = us
        ret[f"err {tag}"] = err
    return ret


@benchmark()
def test_compute_switch_penalty(
    M, N, K, kernel_name, other_kernel_name, dtype=dtypes.bf16
):
    """Two compute kernels run alternately must cost what they cost back to back,
    and each must still produce its own correct result."""
    from aiter.ops.flydsl.a4w4_mxscale_bpreshuffle_gemm_gfx1250 import (
        run_gemm_a4w4_mxscale_bpreshuffle_gfx1250,
    )

    xq, xs, wq, ws, ref = _gfx1250_operands(dtype, M, N, K)
    out = torch.empty((M, N), dtype=dtype)
    names = (kernel_name, other_kernel_name)
    fns = [
        functools.partial(
            run_gemm_a4w4_mxscale_bpreshuffle_gfx1250, xq, wq, xs, ws, out, name
        )
        for name in names
    ]
    # The alternating run overwrites the output, so each kernel is checked on its own first.
    for name, fn in zip(names, fns):
        out.fill_(float("nan"))
        fn()
        assertAllclose(
            ref, out, msg=f"{name}: a4w4 M={M} N={N} K={K}", catastrophic_check=True
        )

    def alternate():
        fns[0]()
        fns[1]()

    _, us_a = run_perftest(fns[0])
    _, us_b = run_perftest(fns[1])
    _, us_ab = run_perftest(alternate)
    assert us_ab <= SWITCH_RATIO_MAX * (us_a + us_b), (
        f"{kernel_name} then {other_kernel_name}: {us_ab:.1f} us alternating vs "
        f"{us_a:.1f} + {us_b:.1f} us back to back"
    )
    return {
        "gfx": get_gfx(),
        "compute us": us_a,
        "compute TFLOPS": 2 * M * N * K / us_a / 1e6,
        "other compute us": us_b,
        "alternating us": us_ab,
    }


# ---- gfx950 OPUS a4w4, layout="plain": row-major inputs (Triton gemm_afp4wfp4) ----
# Native coverage: every case launches the kid it names (never the heuristic's pick)
# and compares against the torch reference. One case per kid class of the a4w4 plain
# family, each on M/N tails (M not a tile multiple, N % 8 but not % 32) through every
# entry: opus_gemm (2D), opus_bmm (3D scales), gemm_afp4wfp4_opus (batched, 2D scales
# with rows > M so the per-batch scale stride is not M * K/32). M/N tails run on the
# kids with M/N boundary handling only; kid 130 ("nob") has none and runs full tiles
# (what it rejects is in check_plain_python_contract, not here).
#   (entry, batch, M, N, K, kid, split_k)
PLAIN_KID_CASES = [
    *(("opus_gemm", 1, 1000, 1032, 1024, kid, 0) for kid in range(100, 106)),
    *(("opus_gemm", 1, 1000, 1032, 1024, kid, 0) for kid in range(110, 116)),
    ("opus_gemm", 1, 512, 512, 1024, 130, 0),  # nob: M, N multiples of 256
    # Odd M on every 2x2 kid with boundary handling: 257 leaves one row in the last
    # M tile (65 rows of a 192-row tile), 1 is a single row of a single tile.
    *(
        ("opus_gemm", 1, 257, 1032, 1024, kid, 0)
        for kid in (*range(100, 106), *range(110, 116))
    ),
    ("opus_gemm", 1, 1, 1032, 1024, 100, 0),
    ("opus_gemm", 1, 1, 1032, 1024, 113, 0),
    *(("opus_gemm", 1, 33, 264, 2048, kid, 0) for kid in range(500, 505)),
    ("opus_gemm", 1, 7, 264, 4096, 500, 4),  # split-K through the fp32 workspace
    ("opus_gemm", 1, 50, 136, 2048, 503, 2),
    ("opus_bmm", 3, 200, 136, 512, 102, 0),
    ("opus_bmm", 2, 40, 520, 1024, 501, 2),
    ("gemm_afp4wfp4_opus", 2, 300, 264, 512, 112, 0),
    ("gemm_afp4wfp4_opus", 3, 17, 72, 1024, 504, 3),
    # Odd K-tile counts >= 3 (K / 256 = 3, 5): the 2x2 pipeline's extra even step and
    # its last, half-used scale panel; the small-tile ring's half-filled last step.
    *(
        ("opus_gemm", 1, 1000, 1032, k, kid, 0)
        for k in (768, 1280)
        for kid in (*range(100, 106), *range(110, 116))
    ),
    *(("opus_gemm", 1, 512, 512, k, 130, 0) for k in (768, 1280)),
    # More tiles than CUs (256): a persistent block runs several tiles, so the next
    # tile's K tile 0 / scale panel 0 are prefetched behind an odd K-tile count.
    ("opus_gemm", 1, 4200, 4104, 768, 100, 0),
    ("opus_gemm", 1, 2200, 2056, 1280, 103, 0),
    ("opus_gemm", 1, 4352, 4352, 768, 130, 0),
    *(
        ("opus_gemm", 1, 33, 264, k, kid, 0)
        for k in (768, 1280)
        for kid in range(500, 505)
    ),
    ("opus_gemm", 1, 7, 264, 1280, 500, 2),
    ("opus_bmm", 3, 200, 136, 768, 102, 0),
    ("gemm_afp4wfp4_opus", 2, 300, 264, 1280, 112, 0),
]
PLAIN_SCALE_PAD = 3  # extra scale rows per batch for the 2D batched scales


def _quant_plain(B, rows, K, dtype, pad=0):
    """Row-major fp4x2 [B, rows, K/2] and e8m0 scales [B, rows + pad, K/32]."""
    quant_func = aiter.get_triton_quant(aiter.QuantType.per_1x32)
    q, sc = quant_func(torch.randn((B * rows, K), dtype=dtype), shuffle=False)
    sc = sc.view(torch.uint8).view(B, rows, K // SCALE_GROUP_SIZE)
    if pad:
        filler = torch.full((B, pad, K // SCALE_GROUP_SIZE), 127, dtype=torch.uint8)
        sc = torch.cat([sc, filler], dim=1)
    return q.view(dtypes.fp4x2).view(B, rows, K // 2), sc.contiguous()


def _ref_plain(xq, wq, xs, ws, dtype):
    return torch.stack(
        [run_torch(xq[b], wq[b], xs[b], ws[b], dtype) for b in range(xq.shape[0])]
    )


def _plain_native_kid(kid, M, N):
    """(registry record, whether the kid handles M / N that end inside a tile) of
    the kid a native case pins. A tail on a kid without boundary handling ("nob")
    is a rejection, not a native case."""
    from csrc.opus_gemm.opus_gemm_common import get_registry

    inst = get_registry("a4w4", get_gfx(), get_cu_num())[kid]
    boundary = inst.co_variant != "nob"
    if not boundary and (M % inst.B_M or N % inst.B_N):
        raise AssertionError(
            f"kid {kid} runs full {inst.B_M}x{inst.B_N} tiles only, got M={M} N={N}"
        )
    return inst, boundary


def _check_plain(name, ref, out):
    assert not out.isnan().any(), f"{name}: unwritten (NaN) output elements"
    err = checkAllclose(
        ref.float(), out.float(), msg=f"{name}: a4w4 plain", catastrophic_check=True
    )
    # No allowance: the M / N tails these cases exist for are under 1% of the elements.
    assert err == 0, f"{name}: {err:.2%} of elements outside rtol/atol"
    return err


@benchmark()
def test_gemm_plain_kid(entry, B, M, N, K, kid, split_k):
    """One exact a4w4 plain kid through one public entry, against the torch reference."""
    from aiter.ops.opus import opus_bmm, opus_gemm
    from aiter.ops.opus.gemm_op_a4w4 import gemm_afp4wfp4_opus

    inst, boundary = _plain_native_kid(kid, M, N)
    dtype = dtypes.bf16
    pad = PLAIN_SCALE_PAD if entry == "gemm_afp4wfp4_opus" else 0
    xq, xs = _quant_plain(B, M, K, dtype, pad)
    wq, ws = _quant_plain(B, N, K, dtype, pad)
    ref = _ref_plain(xq, wq, xs, ws, dtype)
    # NaN sentinel: an output element the kernel never writes fails the check.
    y = torch.full((B, M, N), float("nan"), dtype=dtype)
    kw = {"kid": kid, "family": "a4w4", "layout": "plain", "split_k": split_k}
    if entry == "opus_gemm":
        fn = lambda: opus_gemm(xq[0], wq[0], y[0], x_scale=xs[0], w_scale=ws[0], **kw)
    elif entry == "opus_bmm":
        fn = lambda: opus_bmm(xq, wq, y, x_scale=xs, w_scale=ws, **kw)
    else:
        fn = lambda: gemm_afp4wfp4_opus(
            xq,
            wq,
            xs.view(B * (M + pad), -1),
            ws.view(B * (N + pad), -1),
            y=y,
            kernelId=kid,
            splitK=split_k,
        )
    _, us = run_perftest(fn)
    err = _check_plain(f"{entry} kid {kid}", ref, y)
    return {
        "gfx": get_gfx(),
        "tile": f"{inst.B_M}x{inst.B_N}",
        "M/N boundary": "yes" if boundary else "no (full tiles)",
        "M tail": M % inst.B_M,
        "N tail": N % inst.B_N,
        "us": us,
        "TFLOPS": B * M * N * K * 2 / us / 1e6,
        "err": err,
    }


@benchmark()
def test_gemm_plain(dtype, M, N, K):
    """Triton gemm_afp4wfp4 and its OPUS counterpart (heuristic kid) on row-major inputs."""
    from aiter.ops.opus.gemm_op_a4w4 import gemm_afp4wfp4_opus
    from aiter.ops.opus.policy import a4w4_heuristic_kid
    from aiter.ops.triton.gemm.basic.gemm_afp4wfp4 import gemm_afp4wfp4

    xq, xs = _quant_plain(1, M, K, dtype)
    wq, ws = _quant_plain(1, N, K, dtype)
    ref = _ref_plain(xq, wq, xs, ws, dtype)[0]
    x, w, x_scales, w_scales = xq[0], wq[0], xs[0], ws[0]
    # Triton takes the fp4x2 operands as uint8 (older Triton has no float4 dtype).
    x8, w8 = x.view(torch.uint8), w.view(torch.uint8)
    candidates = {
        "triton": lambda: gemm_afp4wfp4(x8, w8, x_scales, w_scales, dtype),
        "opus": lambda: gemm_afp4wfp4_opus(x, w, x_scales, w_scales, dtype),
    }
    nbytes = x.nbytes + w.nbytes + x_scales.nbytes + w_scales.nbytes + M * N * 2
    ret = {
        "gfx": get_gfx(),
        "opus kid": a4w4_heuristic_kid(M, N, K, 1, gfx=get_gfx(), cu_num=get_cu_num()),
    }
    for name, fn in candidates.items():
        out, us = run_perftest(fn)
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = M * N * K * 2 / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = _check_plain(name, ref, out)
    return ret


def check_plain_large_offset(kid, M, N=32768, K=256):
    """Native coverage of one pinned kid on a Y of > 2^31 elements, where the last M
    tile's offset overflows 32-bit arithmetic: M=65792 puts it at (M - 256) * N =
    2^31 exactly (full tiles); M=65793 is odd, its last tile holds one row and starts
    at 2^31 + 2^23, so that one needs a kid with M/N boundary handling. Only the
    first and last rows are compared against the reference (the full one would need
    8 GiB); the NaN sentinel catches rows the kernel never writes."""
    from aiter.ops.opus import opus_gemm

    inst, boundary = _plain_native_kid(kid, M, N)
    assert M * N > 2**31
    dtype = dtypes.bf16
    xq, xs = _quant_plain(1, M, K, dtype)
    wq, ws = _quant_plain(1, N, K, dtype)
    y = torch.full((M, N), float("nan"), dtype=dtype)
    opus_gemm(xq[0], wq[0], y, kid=kid, family="a4w4", x_scale=xs[0], w_scale=ws[0])
    for rows in (slice(0, 4), slice(M - 4, M)):
        ref = run_torch(xq[0][rows], wq[0], xs[0][rows], ws[0], dtype)
        _check_plain(f"kid {kid} rows {rows.start}:{rows.stop} of M={M}", ref, y[rows])
    del y
    return {
        "kid": kid,
        "tile": f"{inst.B_M}x{inst.B_N}",
        "M/N boundary": "yes" if boundary else "no (full tiles)",
        "M": M,
        "N": N,
        "K": K,
        "M tail": M % inst.B_M,
        "Y elements": M * N,
        "rows compared": f"0:4, {M - 4}:{M}",
        "err": 0,
    }


# (kid, M): pinned to a kid with M/N boundary handling, full tiles and an odd M.
PLAIN_LARGE_OFFSET_CASES = [(100, 65792), (100, 65793)]


def check_plain_co_images():
    """The committed a4w4 .co images are the ones gen_co/gfx950/a4w4/build_info.json
    records (same kids and entry symbols as co_kernels_gfx950_a4w4.json, same sha256),
    and they were built from the pipeline headers of this tree (source_sha256)."""
    from csrc.opus_gemm.opus_gemm_common import (
        A4W4_CO_DIR,
        A4W4_CO_JSON,
        A4W4_CO_PIPELINE_HEADER,
        a4w4_co_kernels_declared,
        a4w4_co_kernels_list,
        co_source_sha256,
    )

    image_dir = os.path.join(os.path.dirname(A4W4_CO_JSON), A4W4_CO_DIR)
    with open(os.path.join(image_dir, "build_info.json")) as f:
        info = json.load(f)
    built = {entry["kid"]: entry for entry in info["kernels"]}
    # The image hashes below only compare two committed files; this ties them to the
    # source: a pipeline / traits header edit without a rebuild changes the hash.
    assert co_source_sha256(A4W4_CO_PIPELINE_HEADER) == info["source_sha256"], (
        f"{A4W4_CO_PIPELINE_HEADER} (or a header it includes) changed since the a4w4 "
        ".co images were built; rebuild with gen_co/build_co.py --arch gfx950 "
        "--family a4w4"
    )
    declared = {kid: k.name for kid, k in a4w4_co_kernels_declared.items()}
    assert {kid: entry["symbol"] for kid, entry in built.items()} == declared
    assert set(a4w4_co_kernels_list) == set(declared), "a declared .co image is missing"
    for kid, entry in built.items():
        with open(os.path.join(image_dir, f"{entry['symbol']}.co"), "rb") as f:
            sha256 = hashlib.sha256(f.read()).hexdigest()
        assert sha256 == entry["co_sha256"], (
            f"kid {kid}: {entry['symbol']}.co does not match build_info.json; "
            "rebuild with gen_co/build_co.py --arch gfx950 --family a4w4"
        )


def _raises(match, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except (ValueError, RuntimeError) as e:  # RuntimeError: a check of the C++ entry
        assert match in str(e), f"expected {match!r} in the error, got: {e}"
        return
    raise AssertionError(f"expected an error with {match!r}")


# CU counts of a gfx950 device other than 256: a 128-CU chip (or a DPX partition of a
# 256-CU one), a QPX and a CPX partition.
PLAIN_OTHER_CUS = (128, 64, 32)
# (M, N, K): the heuristic runs M <= 64 on a small-tile kid and compares the small-tile
# and the 2x2 .co kids above it.
PLAIN_ENABLEMENT_SHAPES = [
    (16, 2048, 4096),
    (64, 4096, 8192),
    (1024, 4096, 4096),
    (4096, 2048, 7168),
]


def _plain_codegen_kids(cu_num):
    """The a4w4 kids the OPUS codegen (the real gen_instances.py; it needs no GPU)
    emits for a gfx950 target with ``cu_num`` CUs."""
    from csrc.opus_gemm import opus_gemm_common as registry

    codegen_dir = os.path.dirname(os.path.abspath(registry.__file__))
    target = f"gfx950/{cu_num}"
    # The codegen imports the tree of this registry, not an installed aiter.
    env = {**os.environ, "GPU_ARCHS": "gfx950"}
    env["PYTHONPATH"] = os.pathsep.join(
        filter(
            None,
            (os.path.dirname(os.path.dirname(codegen_dir)), env.get("PYTHONPATH")),
        )
    )
    with tempfile.TemporaryDirectory() as tmp:
        done = subprocess.run(
            [
                sys.executable,
                os.path.join(codegen_dir, "gen_instances.py"),
                "--working_path",
                tmp,
                "--targets",
                target,
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == 0, f"OPUS codegen failed for {target}:\n{done.stderr}"
        with open(os.path.join(tmp, "compiled_kids.json")) as f:
            keys = [registry.KernelKey.decode(key) for key in json.load(f)]
    return {key.kid for key in keys if key.family == "a4w4"}


def _plain_native_enabled(cu_num):
    """Whether main() runs the native plain cases: on a device with ``cu_num`` CUs the
    plain kids are enabled on. The CPU checks before them run on any gfx950 device."""
    from csrc.opus_gemm.opus_gemm_common import A4W4_PLAIN_CUS

    return cu_num in A4W4_PLAIN_CUS


def check_plain_incomplete_inventory():
    """Without a launch: the heuristic still picks a kid that runs the shape when the
    .co variant its round rule prefers has no image (the registry drops a kid without
    one). Here the persistent kids are missing and 65537 tiles, more than CUs and than
    a small-tile grid takes in z, are left to a one-tile-per-block kid."""
    from unittest import mock

    from aiter.ops.opus import gemm_op_a4w4, policy
    from aiter.ops.opus.gemm_op_a4w4 import _a4w4_plan

    get_registry = gemm_op_a4w4.get_registry

    def no_persistent(*args, **kwargs):
        return {
            kid: inst
            for kid, inst in get_registry(*args, **kwargs).items()
            if inst.kernel_tag != "a4w4_mxfp4_nt_co" or inst.co_variant == "np"
        }

    M, N, K, batch = 1, 8, 256, 65537
    policy.a4w4_heuristic_kid.cache_clear()
    # The heuristic takes its kids from _a4w4_plain_kids (the a4w4 namespace also
    # holds the bpreshuffle kids), which reads the registry in gemm_op_a4w4.
    with mock.patch.object(gemm_op_a4w4, "get_registry", no_persistent):
        kid = policy.a4w4_heuristic_kid(M, N, K, batch, gfx="gfx950", cu_num=256)
    policy.a4w4_heuristic_kid.cache_clear()
    assert get_registry("a4w4", "gfx950", 256)[kid].co_variant == "np", kid
    assert _a4w4_plan("gfx950", 256, kid, M, N, K, batch, 0) == (1, 0)


def check_plain_cu_enablement():
    """Where the plain kids are enabled, without a launch and whatever the device:
    on a 256-CU gfx950 device only (A4W4_PLAIN_CUS). That is a rule on the CU count
    of the device, applied where a kid is selected (a4w4_heuristic_kid), launched
    (get_kernel_instance) or emitted (the codegen). It is not a difference between
    the CU tables of the family, nor in what get_registry returns for them: a
    registry that serves a CU count without a table (a compute partition) from
    another table of the family needs both to be the same for every CU count.

    Returns one row per CU count.
    """
    from aiter.ops.opus.gemm_op_a4w4 import _a4w4_plan
    from aiter.ops.opus.policy import a4w4_heuristic_kid
    from csrc.opus_gemm.opus_gemm_common import (
        A4W4_TAGS,
        KERNEL_REGISTRY,
        get_kernel_instance,
        get_registry,
    )

    gfx, family = "gfx950", "a4w4"

    def names(table):
        return {kid: inst.name for kid, inst in table.items()}

    def plain_kids(table):
        return {kid for kid, inst in table.items() if inst.kernel_tag in A4W4_TAGS}

    def lookup(cu_num, **kwargs):
        """get_registry, or None where the registry serves no gfx950 table to a
        device with ``cu_num`` CUs (it rejects the lookup)."""
        try:
            return get_registry(family, gfx, cu_num, **kwargs)
        except ValueError:
            return None

    def has_instance(kid, cu_num):
        try:
            return (
                get_kernel_instance(gfx, family, kid, torch.bfloat16, cu_num=cu_num)
                is not None
            )
        except ValueError:
            return False

    tables = KERNEL_REGISTRY[family][gfx]
    full = names(tables[256])
    plain = plain_kids(tables[256])
    assert plain
    # The family has the CU tables of every gfx950 family, all with the same kernels:
    # "CU256 only" is not an empty CU128 table.
    for other, arches in KERNEL_REGISTRY.items():
        assert gfx not in arches or sorted(arches[gfx]) == sorted(tables), other
    for cu_num, table in tables.items():
        assert names(table) == full, f"the CU{cu_num} table holds other kernels"
    # The codegen emits the plain kids for the CU256 target only.
    emitted = {cu_num: _plain_codegen_kids(cu_num) & plain for cu_num in tables}
    for cu_num, kids in emitted.items():
        assert kids == (plain if cu_num == 256 else set()), f"gfx950/{cu_num}: {kids}"

    rows = []
    for cu_num in (256, *PLAIN_OTHER_CUS):
        on = cu_num == 256
        assert _plain_native_enabled(cu_num) == on, cu_num  # the gate in main()
        # get_registry returns the same kernels for every CU count it serves, a CU
        # count with a table of its own included: the rule is not a filter in it.
        table = lookup(cu_num)
        assert table is not None or cu_num not in tables, cu_num
        assert table is None or names(table) == full, cu_num
        enabled = plain_kids(lookup(cu_num, enabled_only=True) or {})
        assert enabled == (plain if on else set()), (cu_num, enabled)
        # The heuristic selects a plain kid on CU256, and an explicit kernelId of it
        # plans there (no split-K, no workspace). Elsewhere it rejects.
        picks = set()
        for M, N, K in PLAIN_ENABLEMENT_SHAPES:
            try:
                kid = a4w4_heuristic_kid(M, N, K, 1, gfx=gfx, cu_num=cu_num)
            except ValueError:
                assert not on, (M, N, K)
                continue
            assert on and kid in plain, (cu_num, M, N, K, kid)
            assert _a4w4_plan(gfx, cu_num, kid, M, N, K, 1, 0) == (1, 0)
            picks.add(kid)
        # An explicit kernelId has an instance on CU256 only: no launch plan elsewhere.
        launchable = {kid for kid in plain if has_instance(kid, cu_num)}
        assert launchable == (plain if on else set()), (cu_num, launchable)
        if not on:
            M, N, K = PLAIN_ENABLEMENT_SHAPES[0]
            for kid in sorted(plain):
                _raises("registered OPUS", _a4w4_plan, gfx, cu_num, kid, M, N, K, 1, 0)
        rows.append(
            {
                "device CUs": cu_num,
                "kids in the table": (
                    "no table" if table is None else len(plain_kids(table))
                ),
                "kids enabled": len(enabled),
                "heuristic": ", ".join(f"kid {kid}" for kid in sorted(picks))
                or "rejects",
                "kids with an instance": len(launchable),
                "kids emitted by codegen": (
                    len(emitted[cu_num]) if cu_num in emitted else "-"
                ),
            }
        )
    return pd.DataFrame(rows)


def check_plain_python_contract():
    """What gemm_afp4wfp4_opus, _a4w4_plan and a4w4_heuristic_kid reject or select
    before any launch: illegal shapes, the per-kid limits (one tile over the 2 GiB
    buffer range, the small-tile launch grid, the "nob" kid off full tiles), operand
    dtypes, non-integer ids, split-K candidates and the limits of the split-K reduce
    path. Nothing here runs a kernel on a rejected shape.

    Returns one row per rejection. A rejection is an enforced constraint, not native
    coverage: the kid (or the entry) does not run that shape. Where the heuristic
    still runs the shape, it does so on another kid ("heuristic" column), which says
    nothing about the kid that rejected it.
    """
    from aiter.ops.opus import opus_bmm, opus_gemm
    from aiter.ops.opus.gemm_op_a4w4 import _a4w4_plan, gemm_afp4wfp4_opus
    from aiter.ops.opus.policy import a4w4_heuristic_kid
    from csrc.opus_gemm.opus_gemm_common import A4W4_TAGS, get_registry

    gfx, cu = get_gfx(), get_cu_num()
    pick = functools.partial(a4w4_heuristic_kid, gfx=gfx, cu_num=cu)
    plan = functools.partial(_a4w4_plan, gfx, cu)
    # The a4w4 namespace also holds the layout="bpreshuffle" kids, which neither
    # the heuristic picks nor the plain plan accepts.
    registry = get_registry("a4w4", gfx, cu)
    kids = {k: i for k, i in registry.items() if i.kernel_tag in A4W4_TAGS}
    for kid in sorted(set(registry) - set(kids)):
        _raises("not a layout='plain' kid", plan, kid, 256, 256, 256, 1, 0)
    small = "a4w4_mxfp4_nt_small"
    rejected = []

    def heuristic(M, N, K, batch, split_k):
        """What the entry does with the shape when no kid is given: the heuristic's
        pick, if the plan of that pick accepts the shape."""
        try:
            kid = pick(M, N, K, batch, split_k=split_k)
            plan(kid, M, N, K, batch, split_k)
        except ValueError:
            return "rejects"
        return f"kid {kid}"

    def reject(constraint, match, kid, M, N, K, batch=1, split_k=0):
        """An explicit kid (through _a4w4_plan) or, kid None, the heuristic rejects."""
        if kid is None:
            _raises(match, pick, M, N, K, batch, split_k=split_k)
        else:
            _raises(match, plan, kid, M, N, K, batch, split_k)
        rejected.append(
            {
                "constraint": constraint,
                "rejected by": "heuristic" if kid is None else f"kid {kid}",
                "M": M,
                "N": N,
                "K": K,
                "batch": batch,
                "split_k": split_k,
                "error has": match,
                "heuristic": heuristic(M, N, K, batch, split_k),
            }
        )

    def reject_call(constraint, match, fn, *args, **kwargs):
        """A public entry rejects the call (operands of the M, N, K below)."""
        _raises(match, fn, *args, **kwargs)
        rejected.append(
            {
                "constraint": constraint,
                "rejected by": fn.__name__,
                "M": M,
                "N": N,
                "K": K,
                "batch": 1,
                "split_k": 0,
                "error has": match,
                "heuristic": "-",
            }
        )

    # The heuristic picks a kid that splits K whenever split_k > 1, and the plan
    # accepts its pick (the unsplit pick of the first shape is a .co kid).
    assert kids[pick(1000, 7168, 1024, 1)].kernel_tag != small
    for M, N, K, S in [
        (1000, 7168, 1024, 2),
        (1000, 7168, 1024, 4),
        (7, 264, 4096, 16),
        (300, 264, 512, 2),
        (4096, 4096, 8192, 3),
    ]:
        kid = pick(M, N, K, 1, split_k=S)
        assert kids[kid].kernel_tag == small, f"kid {kid} does not split K"
        assert plan(kid, M, N, K, 1, S)[0] == S
    reject("split_k <= K / 256", "splits K=512 3 ways", None, 100, 64, 512, split_k=3)

    # Illegal shapes fail in Python, in the heuristic and for an explicit kid.
    for M, N, K, constraint, match in [
        (1, 8, 257, "K % 256 == 0", "multiple of 256"),
        (1, 1, 256, "N % 8 == 0", "multiple of 8"),
        (1, 12, 256, "N % 8 == 0", "multiple of 8"),
        (0, 8, 256, "M >= 1", "M >= 1"),
        (1, 8, 0, "K % 256 == 0", "multiple of 256"),
        (1, 8, 2**31, "M, N, K in int32", "int32"),
        (2**31, 8, 256, "M, N, K in int32", "int32"),
    ]:
        reject(constraint, match, None, M, N, K)
        reject(constraint, match, 500, M, N, K)

    # Split-K partials the reduce kernel cannot address (4 * S * M * N >= 2^32).
    partials = "split-K partials < 4 GiB"
    reject(partials, "split-K reduce", 503, 32768, 16384, 512, 1, 2)
    reject(partials, "split-K reduce", 503, 32769, 65536, 512, 1, 2)
    assert plan(503, 16384, 16384, 512, 1, 2)[0] == 2
    # No small-tile kid pads this one under 4 GiB: the heuristic rejects it too.
    reject(partials, "split-K reduce", None, 32768, 16384, 512, 1, 2)
    # Padded to 64x128 tiles the partials are 2^32 bytes, to the smaller tiles less:
    # kid 504 rejects, and the heuristic picks a kid whose partials fit.
    reject(partials, "split-K reduce", 504, 65535, 8072, 512, 1, 2)
    kid = pick(65535, 8072, 512, 1, split_k=2)
    assert kid != 504 and plan(kid, 65535, 8072, 512, 1, 2)[0] == 2
    # The split-K reduce runs one grid.y block per output row: batch * M <= 65535.
    rows = "batch * M <= 65535"
    reject("split-K: " + rows, rows, 503, 65537, 128, 512, 1, 2)
    reject("split-K: " + rows, rows, 503, 32768, 128, 512, 2, 2)
    reject("split-K: " + rows, rows, None, 65537, 128, 512, 1, 2)
    reject("split-K: " + rows, rows, None, 32768, 128, 512, 2, 2)
    assert plan(503, 65535, 128, 512, 1, 2)[0] == 2
    assert plan(503, 65537, 128, 512, 1, 0) == (1, 0)
    assert kids[pick(65535, 128, 512, 1, split_k=2)].kernel_tag == small
    pick(65537, 128, 512, 1)
    # Small-tile launch grid (tiles of N, tiles of M, batch * split_k): y, z <= 65536.
    grid = "launch grid needs"
    grid_y, grid_z = "small-tile grid.y <= 65536", "small-tile grid.z <= 65536"
    assert plan(500, 65536 * 16, 8, 256, 1, 0) == (1, 0)
    reject(grid_y, grid, 500, 65536 * 16 + 1, 8, 256, 1, 0)
    assert plan(500, 1, 8, 256, 65536, 0) == (1, 0)
    reject(grid_z, grid, 500, 1, 8, 256, 65537, 0)
    assert plan(500, 1, 8, 512, 32768, 2)[0] == 2
    reject(grid_z, grid, 500, 1, 8, 512, 40000, 2)
    reject(grid_z, grid, None, 1, 8, 512, 40000, 2)
    # Unsplit, the heuristic leaves the small-tile kids out instead.
    assert kids[pick(1, 8, 256, 65537)].kernel_tag != small
    assert kids[pick(65536 * 64 + 1, 8, 256, 1)].kernel_tag != small
    # Too many rows for kid 500 only: the pick is a kid whose grid fits.
    m = 65536 * 16 + 1
    assert plan(pick(m, 8, 256, 1), m, 8, 256, 1, 0) == (1, 0)
    # One tile of A / B / C is one 32-bit buffer range with int offsets:
    # max(B_M, B_N) * K / 2 and 2 * B_M * N stay below 2^31, per kid. The check
    # guards the range; the kid does not address more than this.
    span = "2 GiB buffer range"
    span_ab, span_c = "one A / B tile <= 2 GiB", "one C tile <= 2 GiB"
    for kid, inst in sorted(kids.items()):
        k_max = (2**31 - 1) // max(inst.B_M, inst.B_N) * 2 // 256 * 256
        n_max = (2**31 - 1) // (2 * inst.B_M) // 256 * 256
        assert plan(kid, 256, 256, k_max, 1, 0) == (1, 0)
        assert plan(kid, 256, n_max, 256, 1, 0) == (1, 0)
        reject(span_ab, span, kid, 256, 256, k_max + 256)
        reject(span_c, span, kid, 256, n_max + 256, 256)
    # 256 * (K / 2) = 2^33 (kid 100) / 128 * (K / 2) = 2^32 (kid 103) wrapped the
    # A range to 0.
    reject(span_ab, span, 100, 128, 8, 2**26)
    reject(span_ab, span, 103, 128, 8, 2**26)
    # The heuristic leaves the kids that do not fit out, down to the smallest tile:
    # the shape then runs on the kid it picks, not on the ones it left out.
    for N, K in [(8, 2**25), (8, 2**26), (2**23, 256), (2**25, 256)]:
        assert plan(pick(128, N, K, 1), 128, N, K, 1, 0) == (1, 0)
    reject(span_ab, span, None, 128, 8, 2**29)
    reject(span_c, span, None, 128, 2**27, 256)

    # A kid without M / N boundary handling ("nob", kid 130) runs full tiles only.
    # The heuristic never picks it off full tiles, and may pick it on them.
    nobs = {kid: inst for kid, inst in kids.items() if inst.co_variant == "nob"}
    assert nobs, "no a4w4 kid without M/N boundary handling is registered"
    for kid, inst in sorted(nobs.items()):
        bm, bn = inst.B_M, inst.B_N
        nob = f"needs M % {bm} == 0 and N % {bn} == 0"
        full = f"kid {kid}: M % {bm} == 0 and N % {bn} == 0"
        assert plan(kid, 2 * bm, 3 * bn, 256, 1, 0) == (1, 0)
        for M, N in [
            (1, bn),
            (2 * bm + 1, bn),
            (bm - 1, bn),
            (bm, bn + 8),
            (2 * bm, bn - 8),
            (1000, 1032),
        ]:
            reject(full, nob, kid, M, N, 256)
            assert kids[pick(M, N, 256, 1)].co_variant != "nob"
            assert kids[pick(M, N, 256, 4)].co_variant != "nob"

    # Operand dtype and id types, checked before the fp4x2 view / int().
    M, N, K = 32, 64, 256
    xq, xs = _quant_plain(1, M, K, dtypes.bf16)
    wq, ws = _quant_plain(1, N, K, dtypes.bf16)
    args = (xq[0], wq[0], xs[0], ws[0])
    bf16_x = torch.zeros((M, K // 2), dtype=torch.bfloat16)
    reject_call(
        "fp4x2 / uint8 x", "fp4x2 or uint8 x", gemm_afp4wfp4_opus, bf16_x, *args[1:]
    )
    reject_call(
        "fp4x2 / uint8 w",
        "fp4x2 or uint8 w",
        gemm_afp4wfp4_opus,
        xq[0],
        bf16_x,
        xs[0],
        ws[0],
    )
    reject_call(
        "integer kernelId",
        "kernelId must be an integer",
        gemm_afp4wfp4_opus,
        *args,
        kernelId=500.5,
    )
    reject_call(
        "integer splitK",
        "splitK must be an integer",
        gemm_afp4wfp4_opus,
        *args,
        splitK=2.7,
    )
    reject_call(
        "bf16 output", "bf16 output", gemm_afp4wfp4_opus, *args, dtype=torch.float16
    )
    # The C++ entry takes e8m0 or uint8 scales, no other one-byte dtype.
    reject_call(
        "e8m0 / uint8 scales",
        "x_scale must be e8m0 or uint8",
        gemm_afp4wfp4_opus,
        xq[0],
        wq[0],
        xs[0].view(torch.int8),
        ws[0],
    )
    # opus_bmm takes the scales batch-first 3D, as in every OPUS family; flattened to
    # 2D [batch * rows, K/32] they are gemm_afp4wfp4_opus's (PLAIN_KID_CASES).
    reject_call(
        "opus_bmm: 3D scales",
        "batch-first 3D x_scale",
        opus_bmm,
        xq,
        wq,
        torch.empty((1, M, N), dtype=dtypes.bf16),
        kid=500,
        family="a4w4",
        x_scale=xs[0],
        w_scale=ws[0],
    )
    # The public entries reject the "nob" kid off full tiles before the launch: the
    # NaN sentinel in Y stays untouched.
    for kid, inst in sorted(nobs.items()):
        nob = f"needs M % {inst.B_M} == 0 and N % {inst.B_N} == 0"
        full = f"kid {kid}: M % {inst.B_M} == 0 and N % {inst.B_N} == 0"
        y = torch.full((M, N), float("nan"), dtype=dtypes.bf16)
        reject_call(
            full,
            nob,
            opus_gemm,
            xq[0],
            wq[0],
            y,
            kid=kid,
            family="a4w4",
            x_scale=xs[0],
            w_scale=ws[0],
        )
        reject_call(full, nob, gemm_afp4wfp4_opus, *args, y=y, kernelId=kid)
        assert y.isnan().all(), f"kid {kid} wrote Y on a rejected shape"
    # uint8 operands are the same bytes as fp4x2.
    ref = gemm_afp4wfp4_opus(*args)
    out = gemm_afp4wfp4_opus(
        xq[0].view(torch.uint8), wq[0].view(torch.uint8), xs[0], ws[0]
    )
    assert torch.equal(ref, out)

    # The plain kids are enabled on CU256 only; on CU128 the error says so.
    _raises(
        "CU256 only", a4w4_heuristic_kid, 256, 256, 256, 1, gfx="gfx950", cu_num=128
    )
    rejected.append(
        {
            "constraint": "gfx950 CU256 only",
            "rejected by": "heuristic (cu_num=128)",
            "M": 256,
            "N": 256,
            "K": 256,
            "batch": 1,
            "split_k": 0,
            "error has": "CU256 only",
            "heuristic": "-",
        }
    )
    return pd.DataFrame(rejected)


@benchmark()
def test_gemm_plain_splitk_heuristic(M, N, K, split_k):
    """gemm_afp4wfp4_opus with splitK and no kernelId: the heuristic's split-capable
    pick, against the torch reference."""
    from aiter.ops.opus.gemm_op_a4w4 import gemm_afp4wfp4_opus
    from aiter.ops.opus.policy import a4w4_heuristic_kid

    dtype = dtypes.bf16
    xq, xs = _quant_plain(1, M, K, dtype)
    wq, ws = _quant_plain(1, N, K, dtype)
    ref = _ref_plain(xq, wq, xs, ws, dtype)
    y = torch.full((M, N), float("nan"), dtype=dtype)
    _, us = run_perftest(
        lambda: gemm_afp4wfp4_opus(xq[0], wq[0], xs[0], ws[0], y=y, splitK=split_k)
    )
    kid = a4w4_heuristic_kid(
        M, N, K, 1, gfx=get_gfx(), cu_num=get_cu_num(), split_k=split_k
    )
    err = _check_plain(f"heuristic kid {kid} splitK {split_k}", ref[0], y)
    return {"kid": kid, "us": us, "err": err}


# gemm_afp4wfp4_opus(splitK=S) without a kernelId: (M, N, K, S).
PLAIN_SPLITK_HEURISTIC_CASES = [
    (1000, 7168, 1024, 2),  # unsplit, the heuristic picks a .co kid here
    (7, 264, 4096, 4),
    (300, 264, 1280, 3),
    # fp32 partials of 2^32 bytes on 64x128 tiles (kid 504), under on smaller tiles.
    (65535, 8072, 512, 2),
]


def tuned_shapes():
    """CSV-selected preshuffle shapes on gfx950; all tuned shapes on gfx1250."""
    gfx950 = get_gfx() == "gfx950"
    try:
        table = pd.read_csv(
            AITER_CONFIGS.AITER_CONFIG_GEMM_A4W4_FILE
            if gfx950
            else AITER_CONFIGS.AITER_CONFIG_GEMM_A4W4_MXSCALE_BPRESHUFFLE_FILE
        )
    except OSError:
        return []  # no tuned shapes on this install
    if "gfx" not in table.columns:
        return []  # legacy overrides have no qualified per-architecture rows
    table = table[(table["gfx"] == get_gfx()) & (table["cu_num"] == get_cu_num())]
    if gfx950:
        table = table[
            table["kernelName"].str.startswith(_A4W4_PRESHUFFLE_PREFIXES, na=False)
        ]
    return sorted(set(table[["M", "N", "K"]].itertuples(index=False, name=None)))


# gfx950 (M, N, K) for gemm_a4w4(dtype=fp16): the tuned row of (16, 512, 7168) is
# an OPUS kernel that replaced a CK kernel, and M=15 pads up to that row. OPUS
# writes FP16 itself; a call it declines (a bias) goes to ASM, which rejects FP16.
FP16_FALLBACK_SHAPES = [(16, 512, 7168), (15, 512, 7168)]
# Share of elements allowed outside rtol / atol 1e-2 of the fp32 reference.
FP16_FALLBACK_ERR_MAX = 0.01
# The tuned tables the fp16 cases run under: the default discovery, which merges
# the model_configs tables, and AITER_CONFIG_GEMM_A4W4 naming the main CSV, which
# is then read alone.
MAIN_CSV = os.path.join(AITER_ROOT_DIR, "aiter/configs/a4w4_blockscale_tuned_gemm.csv")
FP16_TABLES = {"default": None, "main csv": MAIN_CSV}


@contextlib.contextmanager
def a4w4_table(path):
    """Look gfx950 a4w4 shapes up in ``path`` (None: leave the lookup as it is)."""
    from aiter.ops.gemm_op_a4w4 import get_GEMM_config

    def reset():
        # The resolved table path and the rows read from it are both cached.
        type(AITER_CONFIGS).get_config_file.cache_clear()
        get_GEMM_config.cache_clear()
        if hasattr(get_GEMM_config, "gemm_dict"):
            del get_GEMM_config.gemm_dict

    if path is None:
        yield
        return
    old = os.environ.get("AITER_CONFIG_GEMM_A4W4")
    os.environ["AITER_CONFIG_GEMM_A4W4"] = path
    reset()
    try:
        yield
    finally:
        if old is None:
            del os.environ["AITER_CONFIG_GEMM_A4W4"]
        else:
            os.environ["AITER_CONFIG_GEMM_A4W4"] = old
        reset()


def _fp16_kernel(M, N, K):
    """(tuned row gemm_a4w4 finds for this shape, the kernel an fp16 call of it
    runs): a CK or OPUS row itself, or the CK fallback of a Triton / FlyDSL row.
    None when that is no such kernel, where fp16 is unsupported."""
    from aiter.ops.gemm_op_a4w4 import _a4w4_fallback_config, get_GEMM_config

    config = get_GEMM_config(M, N, K)
    if config is None:
        return None, None
    kernel = config
    if str(config["kernelName"]).startswith("opus_"):
        return config, config
    if str(config["kernelName"]).startswith(_A4W4_PRESHUFFLE_PREFIXES):
        kernel = _a4w4_fallback_config(config)
    name = str(kernel["kernelName"])
    return config, kernel if name and not name.startswith("_ZN") else None


def fp16_fallback_shapes():
    """gfx950: every tuned row of a BF16-only backend that keeps a CK fallback, at
    its own M and at the M below it when that pads up to such a row."""
    try:
        table = pd.read_csv(AITER_CONFIGS.AITER_CONFIG_GEMM_A4W4_FILE)
    except OSError:
        return []
    if not {"gfx", "fallbackKernelName"} <= set(table.columns):
        return []
    table = table[(table["gfx"] == get_gfx()) & (table["cu_num"] == get_cu_num())]
    tuned = set(table[["M", "N", "K"]].itertuples(index=False, name=None))
    fallback = table["fallbackKernelName"].fillna("").astype(str)
    rows = table[
        table["kernelName"].str.startswith(_A4W4_PRESHUFFLE_PREFIXES, na=False)
        & (fallback != "")
        & (fallback != "0")
        & ~fallback.str.startswith("_ZN")
    ]
    shapes = []
    for m, n, k in sorted(rows[["M", "N", "K"]].itertuples(index=False, name=None)):
        shapes.append((m, n, k))
        below = (m - 1, n, k)
        if m > 1 and below not in tuned and _fp16_kernel(*below)[1]:
            shapes.append(below)
    return shapes


@benchmark()
def test_gemm_fp16_fallback(table, M, N, K):
    """gfx950: the public gemm_a4w4(dtype=fp16) returns the FP16 result of the
    shape's tuned row: an OPUS kernel writes it itself, a Triton / FlyDSL kernel
    runs its CK fallback. An OPUS row rejects the same call with a bias.
    ``table`` is a key of FP16_TABLES."""
    with a4w4_table(FP16_TABLES[table]):
        return _gemm_fp16_fallback(M, N, K)


def _gemm_fp16_fallback(M, N, K):
    quant_func = aiter.get_triton_quant(aiter.QuantType.per_1x32)
    x = torch.randn((M, K), dtype=dtypes.bf16)
    w = torch.randn((N, K), dtype=dtypes.bf16)
    _, x_scales = quant_func(x, shuffle=False)
    _, w_scales = quant_func(w, shuffle=False)
    x, x_scales_shuffle = quant_func(x, shuffle=True)
    w, w_scales_shuffle = quant_func(w, shuffle=True)
    wshuffle = shuffle_weight(w, layout=(16, 16))
    ref = run_torch(
        x, w, x_scales.view(torch.uint8), w_scales.view(torch.uint8), dtypes.fp16
    )
    config, kernel = _fp16_kernel(M, N, K)
    row = f"{config['kernelName']} keeps" if config else "no tuned row, so"
    assert kernel, f"a4w4 M={M} N={N} K={K}: {row} no kernel for fp16"
    if str(config["kernelName"]).startswith("opus_"):
        # A bias is a call OPUS declines: it goes to ASM, which writes BF16 only.
        _raises(
            "only support BFloat16 output",
            gemm_a4w4,
            x,
            wshuffle,
            x_scales_shuffle,
            w_scales_shuffle,
            torch.ones((1, N), dtype=dtypes.fp32),
            dtype=dtypes.fp16,
            beta=1.0,
        )
    ret = {
        "gfx": get_gfx(),
        "configured kernel": config["kernelName"],
        "fp16 kernel": kernel["kernelName"],
    }
    out, us = run_perftest(
        lambda: gemm_a4w4(
            x, wshuffle, x_scales_shuffle, w_scales_shuffle, dtype=dtypes.fp16
        )
    )
    assert out.dtype == dtypes.fp16 and tuple(out.shape) == (
        M,
        N,
    ), f"a4w4 fp16 M={M} N={N} K={K}: got {out.dtype} {tuple(out.shape)}"
    err = checkAllclose(
        ref.float(),
        out.float(),
        msg=f"tuned fp16: a4w4 M={M} N={N} K={K}",
        catastrophic_check=True,
    )
    assert (
        err <= FP16_FALLBACK_ERR_MAX
    ), f"a4w4 fp16 M={M} N={N} K={K}: {err:.2%} of elements off the reference"
    ret["tuned us"] = us
    ret["tuned TFLOPS"] = M * N * K * 2 / us / 1e6
    ret["tuned TB/s"] = (
        (
            x.nbytes
            + w.nbytes
            + x_scales_shuffle.nbytes
            + w_scales_shuffle.nbytes
            + out.nbytes
        )
        / us
        / 1e6
    )
    ret["tuned err"] = err
    return ret


def _bpreshuffle_kids():
    """The layout="bpreshuffle" kids of the OPUS a4w4 namespace of this GPU (it
    also holds the layout="plain" kids)."""
    from csrc.opus_gemm.opus_gemm_common import A4W4_BPRESHUFFLE_TAGS, get_registry

    return {
        kid: inst
        for kid, inst in get_registry("a4w4", get_gfx(), get_cu_num()).items()
        if inst.kernel_tag in A4W4_BPRESHUFFLE_TAGS
    }


def check_bpreshuffle_cu_enablement():
    """A4W4_PLAIN_CUS (check_plain_cu_enablement) switches the layout="plain" kids
    only: the layout="bpreshuffle" kids of the same namespace are enabled on every
    gfx950 CU table. get_registry(enabled_only=True) lists them there,
    get_kernel_instance has them and the codegen emits them. No launch.

    Returns one row per CU table.
    """
    from csrc.opus_gemm.opus_gemm_common import (
        A4W4_BPRESHUFFLE_TAGS,
        KERNEL_REGISTRY,
        get_kernel_instance,
        get_registry,
    )

    gfx, family = "gfx950", "a4w4"
    rows = []
    for cu_num, table in KERNEL_REGISTRY[family][gfx].items():
        kids = {
            kid
            for kid, inst in table.items()
            if inst.kernel_tag in A4W4_BPRESHUFFLE_TAGS
        }
        assert kids, cu_num
        enabled = kids & set(get_registry(family, gfx, cu_num, enabled_only=True))
        launchable = {
            kid
            for kid in kids
            if get_kernel_instance(gfx, family, kid, torch.bfloat16, cu_num=cu_num)
            is not None
        }
        emitted = kids & _plain_codegen_kids(cu_num)
        for what, got in (
            ("enabled", enabled),
            ("with an instance", launchable),
            ("emitted by codegen", emitted),
        ):
            assert got == kids, f"gfx950/{cu_num}: bpreshuffle kids not {what}: " + str(
                sorted(kids - got)
            )
        rows.append(
            {
                "device CUs": cu_num,
                "kids in the table": len(kids),
                "kids enabled": len(enabled),
                "kids with an instance": len(launchable),
                "kids emitted by codegen": len(emitted),
            }
        )
    return pd.DataFrame(rows)


def opus_a4w4_kid_sweep(dtype=dtypes.bf16):
    """gfx950: every registered OPUS a4w4 kid against the torch reference at the
    M around its boundaries.

    A tuned row also serves the smaller M that pad up to it, so each kid runs
    M below one tile, at +-1 of a 16-row block, of half a tile and of one / one
    and a half / two tiles, plus 3 tiles + 17 rows; N has a partial last tile.
    Only one row of the tuned CSV splits K, so the split-K and small-tile kids
    also run split_k=2. Rows past M of the output must stay untouched.
    """
    from aiter.ops.opus import opus_gemm

    try:
        kids = _bpreshuffle_kids()
    except ValueError:
        return []  # no OPUS a4w4 table for this CU count
    quant_func = aiter.get_triton_quant(aiter.QuantType.per_1x32)
    K = 1024
    rows = []
    for kid, inst in sorted(kids.items()):
        bm, half = inst.B_M, inst.B_M // 2
        Ms = sorted(
            {1, 2, 3, 7, 15, 16, 17, 31, 33}
            | {half - 1, half, half + 1, bm - 1, bm, bm + 1}
            | {bm + half - 1, bm + half + 1, 2 * bm - 1, 2 * bm + 1, 3 * bm + 17}
        )
        N = 2 * inst.B_N + 16
        w = torch.randn((N, K), dtype=dtype)
        _, w_scales = quant_func(w, shuffle=False)
        w, w_scales_shuffle = quant_func(w, shuffle=True)
        wshuffle = shuffle_weight(w, layout=(16, 16))
        splits = (
            (0, 2)
            if inst.kernel_tag == "a4w4_mxfp4_nt_bpreshuffle_small"
            or inst.co_variant == "sk"
            else (0,)
        )
        errs = {split_k: 0.0 for split_k in splits}
        for M in Ms:
            x = torch.randn((M, K), dtype=dtype)
            _, x_scales = quant_func(x, shuffle=False)
            x, x_scales_shuffle = quant_func(x, shuffle=True)
            ref = run_torch(
                x, w, x_scales.view(torch.uint8), w_scales.view(torch.uint8), dtype
            )
            for split_k in splits:
                y = torch.full((M + 4, N), float("nan"), dtype=dtype)
                opus_gemm(
                    x.view(dtypes.fp4x2),
                    wshuffle.view(dtypes.fp4x2),
                    y[:M],
                    kid=kid,
                    family="a4w4",
                    layout="bpreshuffle",
                    x_scale=x_scales_shuffle,
                    w_scale=w_scales_shuffle,
                    split_k=split_k,
                )
                err = checkAllclose(
                    ref.float(),
                    y[:M].float(),
                    msg=f"opus a4w4 kid {kid} M={M} N={N} K={K} split_k={split_k}",
                    catastrophic_check=True,
                )
                assert bool(
                    y[M:].isnan().all()
                ), f"opus a4w4 kid {kid} M={M} N={N} split_k={split_k} wrote past M"
                errs[split_k] = max(errs[split_k], err)
        for split_k in splits:
            rows.append(
                {
                    "kid": kid,
                    "kernel": inst.name,
                    "M": " ".join(map(str, Ms)),
                    "N": N,
                    "K": K,
                    "split_k": split_k,
                    "max err": errs[split_k],
                }
            )
    return rows


def check_opus_bmm(K=512, dtype=dtypes.bf16):
    """Every OPUS a4w4 kid through opus_bmm with 3D [B, rows, K/32] scales, at
    several batch sizes, on whole tiles and (bounded kids) partial tiles."""
    from aiter.ops.opus import opus_bmm

    try:
        kids = _bpreshuffle_kids()
    except ValueError:
        return
    quant_func = aiter.get_triton_quant(aiter.QuantType.per_1x32)
    for B in (2, 3, 4):
        for M, N in ((256, 256), (300, 272)):
            xq, wq, xs, ws, ref = [], [], [], [], []
            for _ in range(B):  # each batch has its own data
                x = torch.randn((M, K), dtype=dtype)
                w = torch.randn((N, K), dtype=dtype)
                _, x_scales = quant_func(x, shuffle=False)
                _, w_scales = quant_func(w, shuffle=False)
                x, x_scales_shuffle = quant_func(x, shuffle=True)
                w, w_scales_shuffle = quant_func(w, shuffle=True)
                x_scales = x_scales.view(torch.uint8)
                w_scales = w_scales.view(torch.uint8)
                ref.append(run_torch(x, w, x_scales, w_scales, dtype))
                xq.append(x.view(dtypes.fp4x2))
                wq.append(shuffle_weight(w, layout=(16, 16)).view(dtypes.fp4x2))
                xs.append(x_scales_shuffle)
                ws.append(w_scales_shuffle)
            XQ, WQ, ref = torch.stack(xq), torch.stack(wq), torch.stack(ref)
            x_scale, w_scale = torch.stack(xs), torch.stack(ws)
            for kid, inst in sorted(kids.items()):
                small = inst.kernel_tag == "a4w4_mxfp4_nt_bpreshuffle_small"
                for split_k in (0, 2) if small else (0,):
                    y = torch.full((B, M, N), float("nan"), dtype=dtype)
                    opus_bmm(
                        XQ,
                        WQ,
                        y,
                        kid=kid,
                        family="a4w4",
                        layout="bpreshuffle",
                        x_scale=x_scale,
                        w_scale=w_scale,
                        split_k=split_k,
                    )
                    checkAllclose(
                        ref.float(),
                        y.float(),
                        msg=f"opus_bmm a4w4 kid {kid} B={B} M={M} N={N} "
                        f"split_k={split_k}",
                        catastrophic_check=True,
                    )


def check_bpreshuffle_launch_limits():
    """What _a4w4_bpreshuffle_plan and the generated launchers reject before a
    launch: a small-tile grid over the limit in y / z (also unsplit, which the
    split-K reduce limit on batch * M does not cover), a tile of A / B / C or the
    scale range of a small-tile kid over 2 GiB, more than 2^31 - 1 .co blocks."""
    from unittest import mock

    from aiter.ops.gemm_op_a4w4 import _gemm_a4w4_preshuffle, _opus_a4w4_kid
    from aiter.ops.opus import opus_bmm
    from aiter.ops.opus.gemm_op_a4w4 import (
        _a4w4_bpreshuffle_plan,
        _opus_gemm_a4w4_bpreshuffle_launch_raw,
    )
    from csrc.opus_gemm import opus_gemm_common

    try:
        kids = _bpreshuffle_kids()
    except ValueError:
        return  # no OPUS a4w4 table for this CU count
    small = "a4w4_mxfp4_nt_bpreshuffle_small"

    def plan(kid, M, N, K, batch, split_k):
        return _a4w4_bpreshuffle_plan(
            get_gfx(), get_cu_num(), kid, M, N, K, batch, split_k
        )

    grid, span, scales = "launch grid needs", "2 GiB buffer range", "scales of one tile"
    for kid, inst in sorted(kids.items()):
        bm, bn = inst.B_M, inst.B_N
        # The shape bounds of the C++ entry, before a split-K workspace is sized.
        for m, n, k, batch in [
            (0, 16, 256, 1),
            (1, 16, 256, 0),
            (1, 8, 256, 1),
            (1, 16, 257, 1),
            (1, 16, 0, 1),
            (2**31, 16, 256, 1),
        ]:
            _raises("OPUS a4w4 needs", plan, kid, m, n, k, batch, 0)
        # One tile of A / B / C: max(B_M, B_N) * K / 2 and 2 * B_M * N below 2^31.
        k_max = (2**31 - 1) // max(bm, bn) * 2 // 256 * 256
        n_max = (2**31 - 1) // (2 * bm) // 256 * 256
        plan(kid, 256, 256, k_max, 1, 0)
        plan(kid, 256, n_max, 256, 1, 0)
        _raises(span, plan, kid, 256, 256, k_max + 256, 1, 0)
        _raises(span, plan, kid, 256, n_max + 256, 256, 1, 0)
        if inst.kernel_tag != small:
            # .co kids launch on grid.x, one block per tile (and K segment).
            assert plan(kid, bm, bn, 256, 2**31 - 1, 1) == (1, 0)
            _raises("blocks", plan, kid, 2 * bm, bn, 256, 2**31 - 1, 1)
            continue
        # Small-tile grid (tiles of N, tiles of M, batch * split_k): y, z <= 65536.
        assert plan(kid, 65536 * bm, bn, 256, 1, 0) == (1, 0)
        _raises(grid, plan, kid, 65536 * bm + 1, bn, 256, 1, 0)
        assert plan(kid, 1, bn, 256, 65536, 0) == (1, 0)
        _raises(grid, plan, kid, 1, bn, 256, 65537, 0)
        assert plan(kid, 1, bn, 512, 32768, 2)[0] == 2
        _raises(grid, plan, kid, 1, bn, 512, 40000, 2)
        # Its scale ranges run to the last 32-row block of M / N: ceil(rows / 32) * K
        # below 2^31.
        assert plan(kid, 32 * 4096, bn, 2**19 - 256, 1, 0) == (1, 0)
        _raises(scales, plan, kid, 32 * 4096, bn, 2**19, 1, 0)
        _raises(scales, plan, kid, 1, 32 * 4096, 2**19, 1, 0)

    def rejected(match, case, fn, y):
        """fn raises with ``match`` and leaves y unwritten: nothing was launched."""
        try:
            fn()
        except (ValueError, RuntimeError) as e:
            assert match in str(e), f"{case}: expected {match!r}, got: {e}"
        else:
            raise AssertionError(f"{case}: expected an error with {match!r}")
        torch.cuda.synchronize()
        assert bool(y.isnan().all()), f"{case}: Y was written"

    def operands(batch, M, N, K):
        rows = lambda r: (r + 31) // 32 * 32
        xq = torch.zeros((batch, M, K // 2), dtype=torch.uint8).view(dtypes.fp4x2)
        wq = torch.zeros((batch, N, K // 2), dtype=torch.uint8).view(dtypes.fp4x2)
        xs = torch.full((batch, rows(M), K // 32), 127, dtype=torch.uint8)
        ws = torch.full((batch, rows(N), K // 32), 127, dtype=torch.uint8)
        y = torch.full((batch, M, N), float("nan"), dtype=dtypes.bf16)
        return xq, wq, y, xs, ws

    # The launches themselves, unsplit (split_k = 1 never reaches the reduce limit):
    # opus_bmm stops in the planner, the raw entry in the generated launcher.
    kid, inst = min((k, i) for k, i in kids.items() if i.kernel_tag == small)

    def check_case(case, shape, match):
        xq, wq, y, xs, ws = operands(*shape)
        rejected(
            match,
            f"opus_bmm kid {kid} {case}",
            lambda: opus_bmm(
                xq,
                wq,
                y,
                kid=kid,
                family="a4w4",
                layout="bpreshuffle",
                x_scale=xs,
                w_scale=ws,
                split_k=0,
            ),
            y,
        )
        rejected(
            match,
            f"raw launch kid {kid} {case}",
            lambda: _opus_gemm_a4w4_bpreshuffle_launch_raw(
                xq, wq, y, xs, ws, None, kid, 1
            ),
            y,
        )

    for case, shape, match in [
        ("batch over grid.z", (65537, 1, inst.B_N, 256), grid),
        ("M tiles over grid.y", (1, 65536 * inst.B_M + 1, inst.B_N, 256), grid),
        (
            "B tile over 2 GiB",
            (
                1,
                1,
                inst.B_N,
                (2**31 - 1) // max(inst.B_M, inst.B_N) * 2 // 256 * 256 + 256,
            ),
            span,
        ),
    ]:
        check_case(case, shape, match)

    # Inputs the planner never passes on, so only the raw entry sees them.
    def raw_rejected(case, kid, shape, split_k, match):
        xq, wq, y, xs, ws = operands(*shape)
        rejected(
            match,
            f"raw launch kid {kid} {case}",
            lambda: _opus_gemm_a4w4_bpreshuffle_launch_raw(
                xq, wq, y, xs, ws, None, kid, split_k
            ),
            y,
        )

    # A split-K .co kid bounds splitK by K / B_K before it forms splitK * B_K
    # (2^24 * 256 = 2^32 wraps to 0 in int).
    sk = [k for k, i in kids.items() if getattr(i, "co_variant", None) == "sk"]
    assert sk, "no split-K .co kid in the OPUS a4w4 bpreshuffle table"
    raw_rejected(
        "splitK=2^24 over K / 256", min(sk), (1, 1, 16, 256), 2**24, "must be >= splitK"
    )
    # K = 2^31 does not fit the int kernel arguments (narrowed, it would pass the
    # tile range check): rejected on the int64 shape. About 21 GiB of operands.
    if torch.cuda.mem_get_info()[0] < 22 * 2**30:
        aiter.logger.info("opus a4w4 bpreshuffle K=2^31 launch: skipped (GPU memory)")
    else:
        raw_rejected("K=2^31", min(kids), (1, 1, 16, 2**31), 1, "M, N, K must be <=")
    # The entry takes e8m0 or uint8 scales, no other one-byte dtype (as plain);
    # gemm_a4w4 takes any one-byte dtype, so its OPUS adapter passes uint8 views.
    ref, x, w, xs, ws = quantize(dtypes.bf16, 32, inst.B_N, 256)
    xs, ws = xs.view(torch.int8), ws.view(torch.int8)
    y = torch.full((1, 32, inst.B_N), float("nan"), dtype=dtypes.bf16)
    xq, wq = x.view(dtypes.fp4x2)[None], w.view(dtypes.fp4x2)[None]
    rejected(
        "x_scale must be e8m0 or uint8",
        f"raw launch kid {kid} int8 scales",
        lambda: _opus_gemm_a4w4_bpreshuffle_launch_raw(xq, wq, y, xs, ws, None, kid, 1),
        y,
    )
    assert _gemm_a4w4_preshuffle(x, w, xs, ws, y[0], inst.name) is not None
    err = checkAllclose(
        ref.float(), y[0].float(), msg="gemm_a4w4, OPUS row, int8 scales"
    )
    assert err == 0, f"gemm_a4w4, OPUS row, int8 scales: {err:.2%} off the reference"
    # The OPUS adapter of gemm_a4w4 declines (-> CK/ASM fallback), with no launch,
    # a shape the planner rejects for the row's kid and a row whose .co image is
    # absent (the registry drops such a kid).
    xq, wq, y, xs, ws = operands(1, 65536 * inst.B_M + 1, inst.B_N, 256)
    assert _gemm_a4w4_preshuffle(xq[0], wq[0], xs[0], ws[0], y[0], inst.name) is None
    assert bool(y.isnan().all()), "a declined OPUS row wrote Y"
    co_kid, co_inst = min((k, i) for k, i in kids.items() if i.kernel_tag != small)
    registry = opus_gemm_common.get_registry

    def without_co_kid(*args, **kwargs):
        return {k: i for k, i in registry(*args, **kwargs).items() if k != co_kid}

    xq, wq, y, xs, ws = operands(1, 32, co_inst.B_N, 256)
    _opus_a4w4_kid.cache_clear()
    with mock.patch.object(opus_gemm_common, "get_registry", without_co_kid):
        assert (
            _gemm_a4w4_preshuffle(xq[0], wq[0], xs[0], ws[0], y[0], co_inst.name)
            is None
        )
    _opus_a4w4_kid.cache_clear()
    assert bool(y.isnan().all()), "a declined OPUS row wrote Y"
    # An fp16 output at a kid without its fp16 image declines too.
    y = y.to(dtypes.fp16)
    with mock.patch.object(co_inst, "output_dtypes", ["bf16_t"]):
        assert (
            _gemm_a4w4_preshuffle(xq[0], wq[0], xs[0], ws[0], y[0], co_inst.name)
            is None
        )
    _opus_a4w4_kid.cache_clear()
    assert bool(y.isnan().all()), "a declined OPUS row wrote Y"
    aiter.logger.info("opus a4w4 bpreshuffle launch limits: rejected before launch")


def check_bpreshuffle_large_offset(kids=(0, 10), M=65792, N=32768, K=256):
    """Pre-compiled bpreshuffle kids on a Y of > 2^31 elements: (M - 256) * N = 2^31,
    so the last tile row's offset overflows 32-bit arithmetic. Only the first and
    last rows are compared against the reference (the full one would need 8 GiB)."""
    from aiter.ops.opus import opus_gemm

    dtype = dtypes.bf16
    quant_func = aiter.get_triton_quant(aiter.QuantType.per_1x32)
    x = torch.randn((M, K), dtype=dtype)
    w = torch.randn((N, K), dtype=dtype)
    _, x_scales = quant_func(x, shuffle=False)
    _, w_scales = quant_func(w, shuffle=False)
    x, x_scales_shuffle = quant_func(x, shuffle=True)
    w, w_scales_shuffle = quant_func(w, shuffle=True)
    wshuffle = shuffle_weight(w, layout=(16, 16))
    x_scales, w_scales = x_scales.view(torch.uint8), w_scales.view(torch.uint8)
    rows_ref = [
        (rows, run_torch(x[rows], w, x_scales[rows], w_scales, dtype))
        for rows in (slice(0, 4), slice(M - 4, M))
    ]
    y = torch.empty((M, N), dtype=dtype)
    for kid in kids:
        y.fill_(float("nan"))
        opus_gemm(
            x.view(dtypes.fp4x2),
            wshuffle.view(dtypes.fp4x2),
            y,
            kid=kid,
            family="a4w4",
            layout="bpreshuffle",
            x_scale=x_scales_shuffle,
            w_scale=w_scales_shuffle,
        )
        for rows, ref in rows_ref:
            checkAllclose(
                ref.float(),
                y[rows].float(),
                msg=f"opus a4w4 kid {kid} rows {rows.start}:{rows.stop} of M={M}",
                catastrophic_check=True,
            )
    del y


# The opt-in FlyDSL decode kernels of gemm_a4w4 (aiter/ops/flydsl/gemm_a4w4_decode.py).
# The checks take no arguments, so pytest collects them too: -k a4w4_decode.
DECODE_SWITCH = "AITER_USE_A4W4_DECODE_GEMM_FLYDSL"
DECODE_MODULE = "aiter.ops.flydsl.gemm_a4w4_decode"
DECODE_SHAPES = (  # (N, K)
    (34816, 5120),
    (5120, 17408),
    (5120, 6144),
    (16384, 5120),
    (14336, 5120),
)
# Both sides of the 16- and 32-row tiles, and every 8 rows past them.
DECODE_ROWS = (1, 4, 8, 9, 16, 17, 24, 32, 33, 40, 48, 56, 64)


def decode_seams():
    """(M, N, K, configuration) at the edges of the kernels' loops."""

    def steps(k_groups, depth):
        """K256 steps: one, a ring of B per K group less one, exact and plus one, and
        K groups of unequal length."""
        full = k_groups * depth
        return sorted({1, full - 1, full, full + 1, full + 2 * k_groups + 1})

    seams = []
    for config in ((32, 2, 4), (64, 1, 3), (32, 4, 3), (16, 8, 2)):
        seams += [(4, 192, k * 256, config) for k in steps(*config[1:])]
    # rows past M in either half of a 16-row tile; 9, 10 and 12 loads of A a lane, of
    # which 10 go in one batch
    seams += [(m, 192, 4352, (32, 2, 4)) for m in (2, 7, 8, 9, 15)]
    seams += [(m, 192, 2560, (16, 1, 2)) for m in (7, 8, 9)]
    for config in (
        (32, 2, 4, "lds", 1),
        (64, 1, 3, "lds", 1),
        (32, 2, 4, "stream", 1),
        (144, 1, 3, "stream", 1),  # does not divide N
        (64, 1, 3, "stream", 3),
        (48, 2, 2, "stream", 2),
    ):
        k_waves, depth, k_parts = config[1], config[2], config[4]
        seams += [(40, 384, k * 256, config) for k in steps(k_waves * k_parts, depth)]
        seams += [(m, 384, 2304, config) for m in (17, 25, 31, 49, 57)]
    return seams


# (builder, text of it, replacement, (M, N, K, configuration)): kernels that must fail.
DECODE_FAULTS = {
    "a K group is not added": (
        "compile_decode_gemm",
        "total = total + part.load()",
        "total = total + part.load() * 0.0",
        (9, 192, 4352, (32, 2, 4)),
    ),
    "B's scale of the wrong 16 columns": (
        "compile_decode_gemm",
        "s_shift = (col_group % 2) * 8",
        "s_shift = (col_group % 2) * 0",
        (9, 192, 4352, (32, 2, 4)),
    ),
    "A read with another swizzle than written": (
        "compile_decode_gemm",
        "(half * 4 + k32) ^ (live_row % 8)",
        "(half * 4 + k32) ^ (live_row % 4)",
        (9, 192, 4352, (32, 2, 4)),
    ),
    "A's scales of the wrong 32 rows": (
        "compile_wide_gemm",
        "slot * s_groups + r // 2",
        "slot * s_groups",
        (40, 384, 4352, (32, 2, 4, "lds")),
    ),
    "the window of A does not move": (
        "compile_wide_gemm",
        "slot = kg * 2 + t % 2 if",
        "slot = kg * 2 if",
        (40, 384, 4352, (32, 2, 3, "stream")),
    ),
    "a part of a split K is not added": (
        "compile_wide_gemm",
        "total = total + parts[p].load()",
        "total = total + parts[p].load() * 0.0",
        (40, 384, 4352, (64, 1, 3, "stream", 3)),
    ),
}


@contextlib.contextmanager
def decode_switch(on):
    """gemm_a4w4 with the switch on or off; yields a spy on the kernels' launches. The
    call warm-up is off: its replay process would not see the patched switch."""
    from aiter.ops import gemm_op_a4w4
    from aiter.ops.flydsl import gemm_a4w4_decode as decode

    with (
        mock.patch.dict(os.environ, AITER_FLYDSL_AOT_WARM_UP_SHAPES="0"),
        mock.patch.object(gemm_op_a4w4, "_USE_FLYDSL_DECODE", on),
        mock.patch.object(
            decode, "_run_compiled", wraps=decode._run_compiled
        ) as launches,
    ):
        yield launches


def decode_operands(M, N, K, seed=0):
    """(A, B, A_scale, B_scale) of gemm_a4w4 and the fp32 product as bf16. One channel
    in 100 is 20 times larger and each weight row has its own power of two, so scales
    differ along K and N."""
    torch.manual_seed(seed)
    x = torch.randn((M, K), dtype=dtypes.bf16)
    x[:, torch.randperm(K)[: max(1, K // 100)]] *= 20
    w = torch.randn((N, K), dtype=dtypes.bf16)
    w *= torch.exp2(torch.randint(-3, 4, (N, 1)).float()).to(dtypes.bf16)
    quant = aiter.get_torch_quant(aiter.QuantType.per_1x32)
    xq, x_scale = quant(x, shuffle=False)
    wq, w_scale = quant(w, shuffle=False)
    ref = run_torch(
        xq, wq, x_scale.view(torch.uint8), w_scale.view(torch.uint8), dtypes.bf16
    )
    scales = [fp4_utils.e8m0_shuffle(s.view(torch.uint8)) for s in (x_scale, w_scale)]
    return (xq, shuffle_weight(wq, layout=(16, 16)), *scales), ref


def decode_own_route(operands):
    """The oracle: gemm_a4w4 without the switch."""
    with decode_switch(False) as launches:
        out = gemm_a4w4(*operands, dtype=dtypes.bf16)
    assert not launches.called
    return out


def decode_errors(out, ref, own):
    """Shares of elements that are off: more than 1 % (bf16 rounds within 0.4 %) from
    the fp32 product, and more than 2 ulp of bf16 from gemm_a4w4's own route, plus as
    much of the column's largest value, as each weight row has its own scale."""
    out, ref, own = out.float(), ref.float(), own.float()
    two_ulp = 2 * torch.finfo(dtypes.bf16).eps
    limit = two_ulp * (own.abs() + own.abs().amax(0))
    within = (out - own).abs() <= limit
    return (
        checkAllclose(ref, out, tol_err_ratio=0, printLog=False),
        (~within).sum().item() / within.numel(),
    )


def check_decode(M, N, K, config=None, seed=0):
    """One call into a NaN-filled output with a sentinel behind it. Returns the operands
    and the row of its table."""
    from aiter.ops.flydsl.gemm_a4w4_decode import run_gemm_a4w4_decode

    operands, ref = decode_operands(M, N, K, seed)
    own = decode_own_route(operands)
    buffer = torch.full((M * N + 64,), float("nan"), dtype=dtypes.bf16)
    buffer[M * N :] = 12288.0
    out = run_gemm_a4w4_decode(*operands, config=config, out=buffer[: M * N].view(M, N))
    case = f"M={M} N={N} K={K} config={config}"
    assert out is not None, f"{case}: declined"
    assert (buffer[M * N :] == 12288.0).all(), f"{case}: wrote past its output"
    err, own_err = decode_errors(out, ref, own)
    assert (err, own_err) == (0, 0), (
        f"{case}: shares of elements off the fp32 product {err:.1e}, "
        f"off gemm_a4w4's own route {own_err:.1e}"
    )
    return operands, {
        "err": err,
        "own route err": own_err,
        "same bits as own route": (out == own).float().mean().item(),
    }


@benchmark()
def test_gemm_decode(M, N, K):
    """The tuned configuration, timed beside gemm_a4w4's own route."""
    operands, row = check_decode(M, N, K)
    for name, on in (("own route", False), ("flydsl", True)):
        with decode_switch(on) as launches:
            # as arguments, so that perftest rotates copies: B comes from memory
            out, us = run_perftest(gemm_a4w4, *operands, dtype=dtypes.bf16)
        assert launches.called == on
        row[f"{name} us"] = us
        row[f"{name} TFLOPS"] = M * N * K * 2 / us / 1e6
        row[f"{name} TB/s"] = sum(t.nbytes for t in (*operands, out)) / us / 1e6
    return row


@benchmark()
def test_gemm_decode_seam(M, N, K, config):
    return check_decode(M, N, K, config)[1]


def test_a4w4_decode_accuracy():
    """Every tuned shape, then the edges of the kernels' loops."""
    if get_cu_num() == 256:
        rows = [test_gemm_decode(m, *nk) for nk in DECODE_SHAPES for m in DECODE_ROWS]
        aiter.logger.info(
            "gemm_a4w4 FlyDSL decode summary (markdown):\n%s",
            pd.DataFrame(rows).to_markdown(index=False),
        )
    else:
        aiter.logger.warning(
            "skipping the tuned a4w4 decode shapes: they need 256 CUs, not %s",
            get_cu_num(),
        )
    rows = [test_gemm_decode_seam(*seam) for seam in decode_seams()]
    aiter.logger.info(
        "gemm_a4w4 FlyDSL decode seams summary (markdown):\n%s",
        pd.DataFrame(rows).to_markdown(index=False),
    )


def test_a4w4_decode_calls():
    """Calls in a row and in a graph: operands rewritten in place give the new product.
    A 3D A gives the same bits as its 2D view. Needs a 256-CU gfx950."""
    from aiter.ops.flydsl.gemm_a4w4_decode import run_gemm_a4w4_decode

    for M, N, K in ((4, 5120, 6144), (32, 5120, 6144), (64, 5120, 17408)):
        operands, ref = decode_operands(M, N, K, seed=1)
        others, other_ref = decode_operands(M, N, K, seed=2)
        own, other_own = decode_own_route(operands), decode_own_route(others)
        captured = []

        def call(operands=operands, captured=captured):
            captured.append(gemm_a4w4(*operands, dtype=dtypes.bf16))

        A = operands[0].view(2, M // 2, K // 2)
        with decode_switch(True) as launches:
            first = gemm_a4w4(*operands, dtype=dtypes.bf16)
            graph = capture(call)
            assert launches.call_count == 3  # eager, capture's warm-up, captured
            three_d = run_gemm_a4w4_decode(A, *operands[1:])
            for tensor, other in zip(operands, others):
                tensor.copy_(other)
            second = gemm_a4w4(*operands, dtype=dtypes.bf16)
            captured[-1].fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            launched = launches.call_count
            # gemm_a4w4 keeps a 3D A on its own route
            assert torch.equal(
                gemm_a4w4(A, *operands[1:], dtype=dtypes.bf16).view(M, N), other_own
            )
            assert launches.call_count == launched
        case = f"M={M} N={N} K={K}"
        assert decode_errors(first, ref, own) == (0, 0), f"{case}: first call"
        assert decode_errors(second, other_ref, other_own) == (0, 0), f"{case}: second"
        assert not torch.equal(first, second), case
        assert torch.equal(captured[-1], second), f"{case}: graph replay"
        assert three_d.shape == (2, M // 2, N), case
        assert torch.equal(three_d.view(M, N), first), f"{case}: 3D A"


def test_a4w4_decode_first_call_in_capture():
    """The first launch of a kernel may be inside a capture, its build and module load
    included. No other test runs these M. Needs a 256-CU gfx950."""
    for M, N, K in ((12, 5120, 6144), (62, 5120, 17408)):
        operands, ref = decode_operands(M, N, K)
        own = decode_own_route(operands)
        captured = []

        def call(operands=operands, captured=captured):
            captured.append(gemm_a4w4(*operands, dtype=dtypes.bf16))

        with decode_switch(True) as launches:
            graph = capture(call, warmups=0)
            assert launches.call_count == 1
            captured[-1].fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            case = f"M={M} N={N} K={K}"
            assert decode_errors(captured[-1], ref, own) == (0, 0), case
            assert torch.equal(gemm_a4w4(*operands, dtype=dtypes.bf16), captured[-1])


def test_a4w4_decode_planted_faults():
    """The comparison passes the right kernel and fails each wrong one."""
    from aiter.ops.flydsl import gemm_a4w4_decode as decode

    for fault, (_, _, _, (M, N, K, config)) in DECODE_FAULTS.items():
        operands, ref = decode_operands(M, N, K)
        own = decode_own_route(operands)
        right = decode.run_gemm_a4w4_decode(*operands, config=config)
        assert decode_errors(right, ref, own) == (0, 0), f"{fault}: the right kernel"
        with (
            planted_decode_kernel(fault) as planted,
            mock.patch.object(decode, "compile_a4w4_decode_gemm", planted),
        ):
            # A kernel that did not run would leave the NaNs.
            wrong = torch.full((M, N), float("nan"), dtype=dtypes.bf16)
            decode.run_gemm_a4w4_decode(*operands, config=config, out=wrong)
        assert wrong.isfinite().all(), f"{fault}: the planted kernel did not run"
        assert min(decode_errors(wrong, ref, own)) > 0, f"not caught: {fault}"


@contextlib.contextmanager
def planted_decode_kernel(fault):
    """compile_a4w4_decode_gemm on the kernel file's text with a fault of DECODE_FAULTS,
    outside the AOT cache. FlyDSL traces the text of the file a function is from, so the
    planted text is a file until the kernel has run."""
    from aiter.ops.flydsl.kernels import mxfp4_gemm_decode as kernels

    builder, text, replacement, _ = DECODE_FAULTS[fault]
    with open(kernels.__file__) as f:
        before, define, after = f.read().partition(f"def {builder}(")
    body, end, rest = after.partition("\n\n\n")
    assert body.count(text) == 1, f"{fault}: {body.count(text)} places in {builder}"
    source = before + define + body.replace(text, replacement) + end + rest
    names = ("tile_n", "k_waves", "num_buffers", "a_mode", "k_parts")

    def launcher(M, N, K, *config):
        return getattr(planted, builder)(M=M, N=N, K=K, **dict(zip(names, config)))

    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "planted.py")
        with open(path, "w") as f:
            f.write(source)
        spec = importlib.util.spec_from_file_location("planted", path)
        planted = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(planted)
        yield SimpleNamespace(lazy=launcher)


def test_a4w4_decode_contract():
    """The table, what the kernels decline and the switch. Needs no GPU."""
    from aiter.aot.flydsl.dry_run import dry_run
    from aiter.ops import gemm_op_a4w4
    from aiter.ops.flydsl import gemm_a4w4_decode as decode
    from aiter.ops.flydsl.kernels.mxfp4_gemm_decode import kernel_name

    def empty(*shape, dtype=torch.uint8, device="cuda:0"):
        return torch.empty(shape, dtype=dtype, device=device)

    def shifted(rows, columns):
        """A contiguous operand one byte off its alignment."""
        return empty(rows * columns + 1)[1:].view(rows, columns)

    def call(M=4, N=5120, K=6144, **changed):
        """gemm_a4w4's arguments."""
        return {
            "A": empty(M, K // 2),
            "B": empty(N, K // 2),
            "A_scale": empty((M + 31) // 32 * 32, K // 32),
            "B_scale": empty(N, K // 32),
            **changed,
        }

    def launch_only():
        return mock.patch.object(decode, "_run_compiled")

    with dry_run("gfx950", 256, python_ops=True), launch_only() as launches:
        # Every kernel of the table and of the seams has a name of its own.
        assert set(decode.TUNED) == set(DECODE_SHAPES)
        kernels = {
            (m, n, k, decode.config_for(m, n, k))
            for n, k in DECODE_SHAPES
            for m in range(1, 65)
        }
        kernels.update(decode_seams())
        names = {kernel_name(m, n, k, *config) for m, n, k, config in kernels}
        assert len(names) == len(kernels)
        for shape in ((0, 5120, 6144), (65, 5120, 6144), (4, 5120, 8192)):
            assert decode.config_for(*shape) is None, shape

        assert decode.try_gemm_a4w4_decode(**call()).shape == (4, 5120)
        assert launches.call_count == 1
        one = empty(1, dtype=torch.float32)
        short = call(M=33)
        short["A_scale"] = short["A_scale"][:32]
        declined = {
            "no rows": call(M=0),
            "65 rows": call(M=65),
            "an A without columns": call(A=empty(4, 0)),
            "an untuned N, K": call(K=8192),
            "a 1D A": call(A=empty(3072)),
            "a 3D A": call(A=empty(2, 2, 3072)),
            "an fp16 output": call(dtype=dtypes.fp16),
            "a row-major B": call(bpreshuffle=False),
            "a shuffled A": call(apreshuffle=True),
            "a bias": call(bias=empty(1, 5120, dtype=torch.float32)),
            "alpha": call(alpha=0.5),
            "beta": call(beta=1.0),
            "NVFP4's scale of A": call(global_A_scale=one),
            "NVFP4's scale of B": call(global_B_scale=one),
            "a B with gaps": call(B=empty(5120, 3088)[:, :3072]),
            "scales of A with gaps": call(A_scale=empty(32, 208)[:, :192]),
            "scales of B with gaps": call(B_scale=empty(5120, 208)[:, :192]),
            "an A off 16 bytes": call(A=empty(4 * 3072 + 8)[8:].view(4, 3072)),
            "a B off 16 bytes": call(B=shifted(5120, 3072)),
            "scales of A off 4 bytes": call(A_scale=shifted(32, 192)),
            "scales of B off 4 bytes": call(B_scale=shifted(5120, 192)),
            "a B of another K": call(B=empty(5120, 3056)),
            "a scale of 32 rows for 33": short,
            "too few scales of B": call(B_scale=empty(5088, 192)),
            "a B of 2-byte elements": call(B=empty(5120, 3072, dtype=torch.int16)),
            "a B on another device": call(B=empty(5120, 3072, device="cpu")),
        }
        for what, arguments in declined.items():
            assert decode.try_gemm_a4w4_decode(**arguments) is None, what
        # Configurations that do not fit their shape.
        for m, n, k, config in (
            (16, 5120, 6144, (32, 2, 4, "lds")),
            (17, 5120, 6144, (32, 2, 4)),
            (48, 5120, 6144, (32, 2, 4, "lds")),  # 162 KiB of LDS
            (32, 5120, 6144, (64, 1, 3, "lds", 2)),  # only "stream" splits K
            (4, 5120, 6272, (32, 2, 4)),
            (4, 5136, 6144, (16, 2, 4)),
        ):
            arguments = call(m, n, k)
            assert decode.run_gemm_a4w4_decode(**arguments, config=config) is None
        assert launches.call_count == 1
        # An explicit None for a_mode launches as a configuration without one does.
        for config in ((32, 2, 4), (32, 2, 4, None), (32, 2, 4, None, 1)):
            with launch_only() as launch:
                assert decode.run_gemm_a4w4_decode(**call(), config=config) is not None
            # the kernel, five addresses and the stream: no buffer for partials
            assert len(launch.call_args.args) == 7, config

        # The switch: on, a declined call goes on with gemm_a4w4's own route; off, the
        # module is not even imported.
        with mock.patch.object(gemm_op_a4w4, "_USE_FLYDSL_DECODE", True):
            assert gemm_a4w4(**call()).shape == (4, 5120)
            assert launches.call_count == 2
            assert gemm_a4w4(**call(M=65)).shape == (65, 5120)
            # Every argument reaches the backend under its own name.
            given = call(
                bias=empty(1, 5120, dtype=torch.float32),
                dtype=dtypes.fp16,
                alpha=0.5,
                beta=2.0,
                bpreshuffle=False,
                apreshuffle=True,
                global_A_scale=one,
                global_B_scale=empty(1, dtype=torch.float32),
            )
            with mock.patch.object(
                decode, "try_gemm_a4w4_decode", autospec=True, return_value=one
            ) as attempt:
                assert gemm_a4w4(**given) is one
            signature = inspect.signature(decode.try_gemm_a4w4_decode)
            args, kwargs = attempt.call_args
            passed = signature.bind(*args, **kwargs).arguments
            assert passed.keys() == given.keys()
            assert all(passed[name] is given[name] for name in given)
        with (
            mock.patch.object(gemm_op_a4w4, "_USE_FLYDSL_DECODE", False),
            mock.patch.dict(sys.modules),
        ):
            del sys.modules[DECODE_MODULE]
            assert gemm_a4w4(**call()).shape == (4, 5120)
            assert DECODE_MODULE not in sys.modules
        assert launches.call_count == 2

    # The table holds for 256 CUs only; a configuration of the caller's for any gfx950.
    for arch, cus, launched in (("gfx950", 128, 1), ("gfx942", 304, 0)):
        with dry_run(arch, cus), launch_only() as launches:
            assert decode.try_gemm_a4w4_decode(**call()) is None
            assert decode.run_gemm_a4w4_decode(**call()) is None
            assert not launches.called
            decode.run_gemm_a4w4_decode(**call(), config=(32, 2, 4))
            assert launches.call_count == launched, (arch, cus)

    # The environment variable, read as aiter is imported.
    code = (
        "import sys; from aiter.ops import gemm_op_a4w4 as op; "
        f"print(op._USE_FLYDSL_DECODE, {DECODE_MODULE!r} in sys.modules)"
    )
    environ = {k: v for k, v in os.environ.items() if k != DECODE_SWITCH}
    for value, expected in ((None, "False False"), ("1", "True False")):
        env = environ if value is None else {**environ, DECODE_SWITCH: value}
        run = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert run.returncode == 0, run.stderr
        assert run.stdout.splitlines()[-1] == expected, (value, run.stdout)


def check_decode_kernels():
    """The checks above, on a gfx950 with FlyDSL."""
    test_a4w4_decode_contract()
    test_a4w4_decode_accuracy()
    test_a4w4_decode_planted_faults()
    if get_cu_num() == 256:  # these call gemm_a4w4 at the tuned shapes
        test_a4w4_decode_calls()
        test_a4w4_decode_first_call_in_capture()


def main():
    # Whole-op arch gate: gate here, not inside the @benchmark fn (that would emit an
    # args-only row).
    if get_gfx() not in SUPPORTED_GFX:
        aiter.logger.warning("a4w4 GEMM unsupported on %s; skipping", get_gfx())
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=dtypes.str2Dtype,
        nargs="*",
        choices=[dtypes.d_dtypes["bf16"]],
        metavar="{bf16}",
        default=[dtypes.d_dtypes["bf16"]],
        help="""Data type.
    e.g.: -d bf16""",
    )
    parser.add_argument(
        "-mnk",
        "--shape",
        type=dtypes.str2tuple,
        nargs="*",
        default=[
            # pure_compute
            (256, 2048, 8192),
            (2048, 8192, 8192),
            (16384, 16384, 16384),
            (32768, 106496, 16384),
            (32768, 16384, 53248),
            (32768, 18432, 16384),
            (32768, 16384, 16384),
            (128, 106496, 16384),
            (128, 16384, 53248),
            (128, 18432, 16384),
            (128, 16384, 16384),
            (64, 106496, 16384),
            (64, 16384, 53248),
            (64, 18432, 16384),
            (64, 16384, 16384),
            (64, 106496, 16384),
            (32, 106496, 16384),
            (32, 16384, 53248),
            (32, 18432, 16384),
            (32, 16384, 16384),
            # qkv_proj
            (1, 1280, 8192),
            (64, 1280, 8192),
            (127, 1280, 8192),
            (129, 1280, 8192),
            (65, 1280, 8192),
            (32, 1280, 8192),
            (64, 1280, 8192),
            (128, 1280, 8192),
            (192, 1280, 8192),
            (256, 1280, 8192),
            (320, 1280, 8192),
            (512, 1280, 8192),
            (1024, 1280, 8192),
            (2048, 1280, 8192),
            (4096, 1280, 8192),
            (8192, 1280, 8192),
            # attn_out
            (1, 8192, 1024),
            (32, 8192, 1024),
            (64, 8192, 1024),
            (128, 8192, 1024),
            (192, 8192, 1024),
            (256, 8192, 1024),
            (320, 8192, 1024),
            (512, 8192, 1024),
            (1024, 8192, 1024),
            (2048, 8192, 1024),
            (4096, 8192, 1024),
            (8192, 8192, 1024),
            (16384, 8192, 1024),
            # tune
            (1552, 8192, 8192),
            (1664, 8192, 8192),
            (1792, 8192, 8192),
            (1920, 8192, 8192),
            (3072, 8192, 8192),
            (1552, 10240, 8192),
            (1664, 10240, 8192),
            (1792, 10240, 8192),
            (1920, 10240, 8192),
            (3072, 10240, 8192),
            (1552, 57344, 8192),
            (1664, 57344, 8192),
            (1792, 57344, 8192),
            (1920, 57344, 8192),
            (3072, 57344, 8192),
            (1552, 8192, 28672),
            (1664, 8192, 28672),
            (1792, 8192, 28672),
            (1920, 8192, 28672),
            (3072, 8192, 28672),
            # gfx950 OPUS rows reached only through the padded-M lookup
            # (M -> tuned M, kid): small-tile 3 -> 4 (415), one-tile 65 -> 128 (12),
            # split-K 97 -> 112 (22), persistent 129 -> 256 (1).
            (3, 512, 4096),
            (65, 59136, 8192),
            (97, 51200, 5120),
            (129, 32768, 512),
        ],
        help="""Shape of mnk.
    e.g. -mnk 1280,8192,1024""",
    )
    parser.add_argument(
        "-pmnk",
        "--plain_shape",
        type=dtypes.str2tuple,
        nargs="*",
        default=[
            (m, n, k)
            for n, k in ((2048, 7168), (3072, 6144), (4096, 4096), (4096, 8192))
            for m in (1, 8, 16, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
        ],
        help="""gfx950: shapes of the row-major (layout="plain") sweep, OPUS vs Triton
    gemm_afp4wfp4.
    e.g. -pmnk 1024,4096,4096""",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="""CSV file containing M, N, K columns (one shape per row); overrides -mnk.
    On gfx1250, with neither -mnk nor --csv, every shape of the tuned CSV runs, plus the
    off-grid M it lacks.
    e.g.: --csv aiter/configs/model_configs/dsr1_a4w4_mxscale_bpreshuffle_tuned_gemm.csv""",
    )
    parser.add_argument(
        "-mnk_splitk",
        "--shape_splitk",
        type=dtypes.str2tuple,
        nargs="*",
        default=[
            (256, 256, 8192),
            (128, 128, 16384),
            (256, 256, 16384),
            (256, 512, 8192),
            (512, 512, 8192),
            (2048, 2048, 8192),
        ],
        help="""Shapes of mnk for split K (log2_k_split 1..3) with the 256x256 kernels.
    e.g. -mnk_splitk 256,256,8192""",
    )
    parser.add_argument(
        "--shape_fp16",
        type=dtypes.str2tuple,
        nargs="*",
        default=FP16_FALLBACK_SHAPES,
        help="""gfx950 shapes of mnk for an fp16 output, each with a tuned row that is a CK
    or OPUS kernel or keeps a CK kernel; an OPUS row also rejects the call with a
    bias. The default also runs every tuned row with a CK fallback.
    e.g. --shape_fp16 16,512,7168""",
    )
    args = parser.parse_args()

    gfx1250 = get_gfx() == "gfx1250"
    if gfx1250 and _FLYDSL_AVAILABLE:
        switch_rows = [test_compute_switch_penalty(*case) for case in SWITCH_CASES]
        aiter.logger.info(
            "a4w4 compute kernels run alternately vs back to back (markdown):\n%s",
            pd.DataFrame(switch_rows).to_markdown(index=False),
        )
    if args.csv is not None:
        if not os.path.exists(args.csv):
            raise FileNotFoundError(f"CSV file not found: {args.csv}")
        shapes_df = pd.read_csv(args.csv)
        print(f"Loaded {len(shapes_df)} shapes from {args.csv}", flush=True)
        shapes = [
            (int(m), int(n), int(k))
            for m, n, k in shapes_df[["M", "N", "K"]].itertuples(index=False)
        ]
    elif gfx1250 and args.shape is parser.get_default("shape"):
        # The built-in -mnk list is gfx950's; here the tuned table's shapes run.
        shapes = tuned_shapes()
        if not shapes:
            aiter.logger.warning(
                "no tuned a4w4 shapes for gfx1250 cu_num=%s; pass -mnk or --csv",
                get_cu_num(),
            )
            return
        shapes.extend(OFF_GRID_SHAPES)
    else:
        shapes = args.shape
        if not gfx1250 and args.shape is parser.get_default("shape"):
            shapes = list(dict.fromkeys([*shapes, *tuned_shapes()]))
    df = []
    for dtype in args.dtype:
        for m, n, k in shapes:
            ret = test_gemm(dtype, m, n, k)
            df.append(ret)
    df = pd.DataFrame(df)
    df_md = df.to_markdown(index=False)
    aiter.logger.info("gemm_a4w4 summary (markdown):\n%s", df_md)
    if get_gfx() == "gfx950" and args.shape is parser.get_default("shape"):
        if args.csv is None:
            check_asm_last_tile_at_allocation_end()
            check_asm_4gib_operands()
        check_bpreshuffle_large_offset()
        for out_dtype in (dtypes.bf16, dtypes.fp16):  # every kid writes both
            sweep = pd.DataFrame(opus_a4w4_kid_sweep(out_dtype))
            if not sweep.empty:
                aiter.logger.info(
                    "opus a4w4 kid sweep, %s output (markdown):\n%s",
                    out_dtype,
                    sweep.to_markdown(index=False),
                )
            check_opus_bmm(dtype=out_dtype)
        check_bpreshuffle_launch_limits()
        if _FLYDSL_AVAILABLE:
            check_decode_kernels()
        df = check_bpreshuffle_cu_enablement()
        aiter.logger.info(
            "gemm_a4w4 bpreshuffle kids by the CU table, no launch (markdown):\n%s",
            df.to_markdown(index=False),
        )
    if get_gfx() == "gfx950":  # the gfx1250 tables hold no BF16-only backend rows
        rows = []
        for table, path in FP16_TABLES.items():
            fp16_shapes = args.shape_fp16
            if args.shape_fp16 is parser.get_default("shape_fp16"):
                with a4w4_table(path):
                    fp16_shapes = list(
                        dict.fromkeys([*fp16_shapes, *fp16_fallback_shapes()])
                    )
            rows += [test_gemm_fp16_fallback(table, *shape) for shape in fp16_shapes]
        df = pd.DataFrame(rows)
        aiter.logger.info(
            "gemm_a4w4 fp16 fallback summary (markdown):\n%s",
            df.to_markdown(index=False),
        )

    if gfx1250:
        return  # the split-K test runs the gfx950 256x256 kernels
    df = []
    for dtype in args.dtype:
        for m, n, k in args.shape_splitk:
            for log2_k_split in (1, 2, 3):
                df.append(test_gemm_splitk(dtype, m, n, k, log2_k_split))
    df = pd.DataFrame(df)
    df_md = df.to_markdown(index=False)
    aiter.logger.info("gemm_a4w4 split K summary (markdown):\n%s", df_md)

    if get_gfx() == "gfx950":  # the OPUS a4w4 plain family is gfx950-only
        check_plain_co_images()
        df = check_plain_cu_enablement()
        aiter.logger.info(
            "gemm_a4w4 plain kids by the CU count of the device, no launch "
            "(markdown):\n%s",
            df.to_markdown(index=False),
        )
        check_plain_incomplete_inventory()
        if not _plain_native_enabled(get_cu_num()):
            aiter.logger.warning(
                "the a4w4 plain kids are not enabled on a gfx950 device with %s CUs; "
                "skipping their native cases",
                get_cu_num(),
            )
            return
        df = pd.DataFrame([test_gemm_plain_kid(*case) for case in PLAIN_KID_CASES])
        aiter.logger.info(
            "gemm_a4w4 plain kids summary, native: each kid launched and compared "
            "with the reference (markdown):\n%s",
            df.to_markdown(index=False),
        )
        df = check_plain_python_contract()
        aiter.logger.info(
            "gemm_a4w4 plain enforced constraints: %d rejections before launch, "
            "not native coverage (markdown):\n%s",
            len(df),
            df.to_markdown(index=False),
        )
        df = pd.DataFrame(
            [
                test_gemm_plain_splitk_heuristic(*case)
                for case in PLAIN_SPLITK_HEURISTIC_CASES
            ]
        )
        aiter.logger.info(
            "gemm_a4w4 plain split-K heuristic summary (markdown):\n%s",
            df.to_markdown(index=False),
        )
        df = pd.DataFrame(
            [check_plain_large_offset(*case) for case in PLAIN_LARGE_OFFSET_CASES]
        )
        aiter.logger.info(
            "gemm_a4w4 plain large-offset summary, native (markdown):\n%s",
            df.to_markdown(index=False),
        )
        df = pd.DataFrame(
            [
                test_gemm_plain(dtype, m, n, k)
                for dtype in args.dtype
                for m, n, k in args.plain_shape
            ]
        )
        aiter.logger.info(
            "gemm_a4w4 plain summary, native on the heuristic's pick ('opus kid'; "
            "not coverage of any other kid) (markdown):\n%s",
            df.to_markdown(index=False),
        )


if __name__ == "__main__":
    main()
