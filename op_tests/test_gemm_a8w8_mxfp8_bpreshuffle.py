# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MXFP8 (1x32 e8m0 scales) bpreshuffle GEMM.

Runs every tuned (M, N, K) of this arch by default (an untuned gfx950 falls
back to a default shape list), or the shapes given by -mnk, through
gemm_a8w8_mxfp8_bpreshuffle and checks it against an fp32 reference.

Both gfx950 and gfx1250 read row-major x_scale [M, K/32]. gfx950 reads
row-major w_scale [N, K/32]; gfx1250 reads 32x4 shuffled w_scale, as laid out
by shuffle_mxfp8_bpreshuffle_scale (whose layout test_w_scale_layout checks).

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


@benchmark()
def test_gate_up(m, n, k, activation, swiglu_limit):
    """Shared gate/up with runtime activation limits and nonuniform MX scales."""
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale_bpreshuffle
    from aiter.utility.fp4_utils import e8m0_to_f32, f32_to_mx_e8m0_scale
    from aiter.utility.mx_types import MxDtypeInt

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(2026)
    fp8 = torch.float8_e4m3fn
    # Integer FP8 payloads make the GEMM exact before its BF16 boundary, while
    # varying scales detect a wrong row/block and produce values past the clamp.
    x = torch.randint(-2, 3, (m, k), device=device, generator=gen).to(fp8)
    w = torch.randint(-2, 3, (n, k), device=device, generator=gen).to(fp8)
    sx = torch.randint(124, 128, (m, k // 32), device=device, generator=gen).to(
        torch.uint8
    )
    sw = torch.randint(124, 128, (n // 32, k // 32), device=device, generator=gen).to(
        torch.uint8
    )
    xd = x.float() * e8m0_to_f32(sx).repeat_interleave(32, 1)
    wd = w.float() * e8m0_to_f32(sw).repeat_interleave(32, 0).repeat_interleave(32, 1)
    gu = (xd @ wd.t()).to(torch.bfloat16).float()
    gate, up = gu[:, 0::2], gu[:, 1::2]
    limit = swiglu_limit or (7.0 if activation == "swiglu" else float("inf"))
    if limit < float("inf") and activation != "situv2":
        assert (gate > limit).any() and (gate < -limit).any()
        assert (up > limit).any() and (up < -limit).any()
        gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
    if activation == "swiglu":
        mid = gate * torch.sigmoid(1.702 * gate) * (up + 1.0)
    elif activation == "situv2":
        mid = 4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)
        mid = mid * (25.0 * torch.tanh(up / 25.0))
    else:
        mid = torch.nn.functional.silu(gate) * up
    mid = mid.to(torch.bfloat16).float().reshape(m, n // 64, 32)
    amax = mid.abs().amax(-1).clamp_min(1e-10)
    ref_scale = f32_to_mx_e8m0_scale(amax, dtype=MxDtypeInt.FP8_E4M3).view(torch.uint8)
    scale = e8m0_to_f32(ref_scale).unsqueeze(-1)
    ref = ((mid / scale).to(fp8).float() * scale).reshape(m, n // 2)
    out = torch.full((m, n // 2), float("nan"), device=device).to(fp8)
    out_scale = torch.full_like(ref_scale, 255)
    weight = shuffle_weight(w, (16, 16))
    act = {
        "silu": aiter.ActivationType.Silu,
        "swiglu": aiter.ActivationType.Swiglu,
        "situv2": aiter.ActivationType.Situv2,
    }[activation]
    candidates = {
        "gate_up": lambda: gemm_a8w8_blockscale_bpreshuffle(
            x,
            weight,
            sx.view(dtypes.fp8_e8m0),
            sw.view(dtypes.fp8_e8m0),
            dtype=fp8,
            out=out,
            y_scale_out=out_scale,
            gate_up=True,
            activation=act,
            swiglu_limit=swiglu_limit,
        ),
    }
    ret = {"gfx": get_gfx()}
    flops = 2 * m * n * k
    nbytes = sum(
        t.numel() * t.element_size() for t in (x, weight, sx, sw, out, out_scale)
    )
    for name, fn in candidates.items():
        _, us = run_perftest(fn, num_iters=30, num_rotate_args=1)
        got = out.float() * e8m0_to_f32(out_scale).repeat_interleave(32, 1)
        # One FP8 rounding step can differ at a tie after approximate sigmoid.
        err = checkAllclose(ref, got, rtol=0.126, atol=2e-4, tol_err_ratio=0)
        assert err == 0, f"{activation} limit={swiglu_limit}: activation mismatch"
        assert checkAllclose(ref_scale.float(), out_scale.float(), rtol=0, atol=0) == 0
        ret.update(
            {
                f"{name} us": us,
                f"{name} TFLOPS": flops / us / 1e6,
                f"{name} TB/s": nbytes / us / 1e6,
                f"{name} err": err,
            }
        )
    return ret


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


def tuned_shapes():
    table = pd.read_csv(AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_MXFP8_BPRESHUFFLE_FILE)
    table = table[(table["gfx"] == get_gfx()) & (table["cu_num"] == get_cu_num())]
    shapes = list(table[["M", "N", "K"]].itertuples(index=False, name=None))
    if not shapes and get_gfx() == "gfx950":
        return DEFAULT_MNK_GFX950  # not tuned on this machine yet
    return shapes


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
        "--gate-up-mnk",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(1, 256, 512), (65, 256, 512), (65, 4608, 5120)],
        help="Shared gate/up GEMM shapes (gfx1250).",
    )
    parser.add_argument(
        "--activation",
        choices=["silu", "swiglu", "situv2"],
        nargs="*",
        default=["silu", "swiglu", "situv2"],
    )
    parser.add_argument("--swiglu-limit", type=float, nargs="*", default=[0.0, 10.0])
    args = parser.parse_args()

    test_w_scale_layout()
    if get_gfx() not in ("gfx950", "gfx1250"):
        print(f"skip: gfx950 / gfx1250 only, got {get_gfx()}")
    else:
        shapes = tuned_shapes() if args.mnk is None else args.mnk
        if args.mnk is None and get_gfx() == "gfx950":
            shapes = shapes + RAGGED_K_MNK_GFX950
        df = pd.DataFrame([test_gemm(*mnk) for mnk in shapes])
        aiter.logger.info(f"gemm_a8w8_mxfp8_bpreshuffle summary:\n{df.to_markdown()}")
    if get_gfx() == "gfx950":
        df = pd.DataFrame(
            [test_gemm_8wave_preshuffled_scales(*mnk) for mnk in args.mnk_preshuffled]
        )
        aiter.logger.info(f"8-wave preshuffled scales summary:\n{df.to_markdown()}")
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
        rows = [
            test_gate_up(*mnk, act, limit)
            for mnk, act, limit in itertools.product(
                args.gate_up_mnk, args.activation, args.swiglu_limit
            )
        ]
        aiter.logger.info(
            "Shared gate/up summary:\n%s", pd.DataFrame(rows).to_markdown(index=False)
        )


if __name__ == "__main__":
    main()
