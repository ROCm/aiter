# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""``aiter.ops.flydsl.mxfp8_decode_linear``: the shuffled-code MXFP8 quantizer + decode GEMM on the MiniMax-M3.1 TP4
QKV (N 2560 x K 6144) and o_proj (N 6144 x K 2048) at every measured row.

- Quantizer: the codes and scales are byte-identical to a torch reference of the rule (per-32 e8m0 byte
  clamp(ceil(log2(amax / 448)) + 127, 1, 254) from the bf16 maximum, e4m3 round to nearest even), laid out
  by ``shuffle_weight(layout=(16, 16))`` / ``shuffle_scale_a16w4``; pad rows get zero codes.
- GEMM: the bf16 output against the fp32 product of the dequantized operands (one rounding at the end), and
  bitwise repeatable; a ragged M (not a multiple of the row tile) leaves the rows past M untouched.
- ``--perf``: the op against ``per_group_quant_hip`` + ``gemm_a8w8_blockscale(isBpreshuffled=True)`` (the path
  a caller with a bf16 activation takes today), cold rotated weights, graph replay.
"""

import argparse
import sys

import pytest
import torch

from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl import mxfp8_decode_linear as op
from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight
from aiter.test_common import checkAllclose

needs_gfx950 = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx_runtime() != "gfx950", reason="gfx950 only"
)
SHAPES = ((2560, 6144), (6144, 2048))
REPEATS = 50
ROWS = {
    (2560, 6144): [129, 150, 192, 255, 288, 300, 384, 449, 512],
    (6144, 2048): [
        33,
        48,
        64,
        70,
        80,
        96,
        128,
        160,
        192,
        256,
        300,
        320,
        384,
        448,
        500,
        512,
    ],
}


def ref_quant(x):
    """bf16 [M, K] -> (e4m3 codes [M, K], e8m0 bytes [M, K / 32]) by the kernel's rule."""
    m, k = x.shape
    g = x.view(m, k // 32, 32)
    amax = (
        g.float().abs().amax(-1).to(torch.bfloat16)
    )  # exact: a bf16 maximum is a bf16 value
    bits = amax.view(torch.int16).to(torch.int32) & 0x7FFF
    t = (bits + 0x1F) >> 7
    sb = (t.clamp(min=9) - 8).to(
        torch.uint8
    )  # never 0: the byte is the conversion's scale
    scale = torch.exp2(sb.to(torch.float32) - 127)
    codes = (g.float() / scale[..., None]).to(dtypes.fp8).view(m, k)
    return codes, sb


def dequant(codes, scale_bytes):
    m, k = codes.shape
    s = torch.exp2(scale_bytes.float() - 127)
    return (codes.float().view(m, k // 32, 32) * s[..., None]).view(m, k)


def make_weight(n, k, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn(n, k, generator=g, device="cuda") * 0.05).to(dtypes.fp8)
    ws = torch.randint(
        118, 130, (n, k // 32), generator=g, dtype=torch.uint8, device="cuda"
    )
    return w, ws


def run_quant(x, tile_m):
    """The op's quantizer alone (as ``mxfp8_decode_linear`` launches it)."""
    from aiter.ops.flydsl.kernels.mxfp8_quant_shuffled import (
        compile_mxfp8_quant_shuffled,
    )
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

    m, k = x.shape
    rows = -(-m // tile_m) * tile_m
    srows = -(-rows // 32) * 32
    codes = torch.full((rows, k), 0xAB, dtype=torch.uint8, device="cuda")
    scales = torch.empty((srows, k // 32), dtype=torch.uint8, device="cuda")
    n_tiles = (srows // 32) * (k // 256)
    _run_compiled(
        compile_mxfp8_quant_shuffled(K=k),
        x.data_ptr(),
        codes.data_ptr(),
        scales.data_ptr(),
        m,
        rows,
        n_tiles,
        n_tiles,
        torch.cuda.current_stream(),
    )
    return codes, scales


@needs_gfx950
@pytest.mark.parametrize("n,k", SHAPES)
def test_quant_bytes(n, k):
    for m in ROWS[(n, k)]:
        tile_m = op.config(m, n, k)[0]
        g = torch.Generator(device="cuda").manual_seed(m)
        x = (torch.randn(m, k, generator=g, device="cuda") * 3).to(torch.bfloat16)
        x[0, :64] = 0  # an all-zero group (byte 1, the clamp)
        x[1, 32:64] *= 1e-30  # a tiny group
        # a group whose maximum is 2^-120, below the byte-1 boundary: exact powers of two, so the
        # stored codes and scale must give the inputs back exactly (checked independently below)
        boundary = torch.tensor([1.0, -0.5, 0.25, -1.0] * 8, device="cuda") * 2.0**-120
        x[2, :32] = boundary.to(torch.bfloat16)
        codes, scales = run_quant(x, tile_m)
        torch.cuda.synchronize()
        rq, rs = ref_quant(x)
        rows, srows = codes.shape[0], scales.shape[0]
        rq_pad = torch.zeros((rows, k), dtype=torch.uint8, device="cuda")
        rq_pad[:m] = rq.view(torch.uint8)
        rs_pad = torch.zeros((srows, k // 32), dtype=torch.uint8, device="cuda")
        rs_pad[:m] = rs
        want_codes = shuffle_weight(rq_pad.view(dtypes.fp8), layout=(16, 16)).view(
            torch.uint8
        )
        want_scales = shuffle_scale_a16w4(rs_pad.view(dtypes.fp8_e8m0), 1, False).view(
            torch.uint8
        )
        assert torch.equal(codes.view(-1), want_codes.view(-1)), f"codes M={m}"
        # scale rows past M are don't-care for the GEMM (their codes are zero); compare the real rows' bytes
        got_s = scales.view(-1)[: want_scales.numel()]
        live = (
            shuffle_scale_a16w4(
                (torch.arange(srows, device="cuda")[:, None] < m)
                .expand(srows, k // 32)
                .to(torch.uint8)
                .view(dtypes.fp8_e8m0),
                1,
                False,
            )
            .view(torch.uint8)
            .view(-1)
            .bool()
        )
        assert torch.equal(got_s[live], want_scales.view(-1)[live]), f"scales M={m}"
        # independent of the reference rule: the boundary group round-trips exactly
        row2 = codes.view(-1)[
            torch.tensor(
                [
                    (2 // 16) * 16 * k
                    + (c // 64) * 1024
                    + ((c % 64) // 16) * 256
                    + (2 % 16) * 16
                    + c % 16
                    for c in range(32)
                ],
                device="cuda",
            )
        ]
        sbyte = rs[2, 0].item()  # equal to the kernel's byte (scales checked above)
        assert (
            sbyte == 1
        ), f"boundary group byte {sbyte}, want 1 (clamp of ceil(log2(2^-120 / 448)) + 127)"
        back = row2.view(dtypes.fp8).float() * 2.0 ** (sbyte - 127)
        assert torch.equal(back, boundary), f"boundary group M={m}: scale byte {sbyte}"


@needs_gfx950
@pytest.mark.parametrize("n,k", SHAPES)
def test_gemm(n, k):
    w, ws = make_weight(n, k)
    wsh = shuffle_weight(w, layout=(16, 16))
    wss = op.shuffle_weight_scale(ws)
    wd = dequant(w, ws)
    for m in ROWS[(n, k)]:
        g = torch.Generator(device="cuda").manual_seed(1000 + m)
        x = (torch.randn(m, k, generator=g, device="cuda") * 2).to(torch.bfloat16)
        out = torch.full((m + 3, n), 7.0, dtype=torch.bfloat16, device="cuda")
        y = op.mxfp8_decode_linear(x, wsh, wss, out=out[:m])
        y2 = op.mxfp8_decode_linear(x, wsh, wss)
        torch.cuda.synchronize()
        assert torch.equal(y.view(torch.int16), y2.view(torch.int16)), f"repeat M={m}"
        # many launches of the same row: a register race would show up as an occasional mismatch
        for _ in range(REPEATS):
            y3 = op.mxfp8_decode_linear(x, wsh, wss)
            assert torch.equal(
                y.view(torch.int16), y3.view(torch.int16)
            ), f"repeat M={m}"
        assert torch.all(out[m:] == 7.0), f"rows past M written, M={m}"
        rq, rs = ref_quant(x)
        ref = dequant(rq, rs) @ wd.T
        # elementwise: one bf16 rounding of the output (2^-8 relative) plus fp32 summation order;
        # outputs are O(10) here, so atol 0.05 covers the near-zero sums. No element may miss.
        miss = checkAllclose(
            ref,
            y.float(),
            rtol=1e-2,
            atol=5e-2,
            tol_err_ratio=0.0,
            msg=f"M={m}",
            printLog=False,
        )
        assert miss == 0, f"M={m}: {miss:.2%} of the elements outside tolerance"
        err = ((y.float() - ref).norm() / ref.norm()).item()
        assert err < 4e-3, f"M={m}: rel L2 {err:.2e}"  # bf16 output rounding ~2e-3


@needs_gfx950
def test_unsupported():
    assert op.config(128, 2560, 6144) is None and op.config(513, 6144, 2048) is None
    assert op.config(32, 6144, 2048) is None and op.config(64, 4096, 4096) is None
    w, ws = make_weight(6144, 2048)
    wsh, wss = shuffle_weight(w, layout=(16, 16)), op.shuffle_weight_scale(ws)
    x = torch.zeros(64, 2048, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError):  # no row for 16 rows
        op.mxfp8_decode_linear(x[:16], wsh, wss)
    with pytest.raises(ValueError):  # a weight that is not e4m3
        op.mxfp8_decode_linear(x, wsh.view(torch.uint8), wss)
    with pytest.raises(ValueError):  # the right count of scales, but not one byte each
        bad = torch.zeros(6144 * 64, dtype=torch.float32, device="cuda")
        op.mxfp8_decode_linear(x, wsh, bad)
    with pytest.raises(ValueError):  # an fp16 activation
        op.mxfp8_decode_linear(x.half(), wsh, wss)


def perf(shapes=SHAPES, rows=(64, 128, 256, 384, 512), copies=24):
    """us per call (device time, graph replay over ``copies`` weight copies): this op vs the HIP quantizer +
    the preshuffled MXFP8 bmm on row-major codes."""
    import collections

    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale
    from aiter.ops.quant import per_group_quant_hip

    def device_us(fn):
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        graph.replay()
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as p:
            for _ in range(10):
                graph.replay()
            torch.cuda.synchronize()
        tot = collections.defaultdict(float)
        for e in p.events():
            if e.device_type == torch.autograd.DeviceType.CUDA:
                tot[e.name] += e.device_time_total
        return sum(tot.values()) / (10 * copies)

    print(
        "| N x K | M | quant + bmm (us) | this op (us) | change |\n|---|---|---|---|---|"
    )
    for n, k in shapes:
        ws_list = []
        for i in range(copies):
            w, ws = make_weight(n, k, seed=i)
            ws_list.append(
                (shuffle_weight(w, layout=(16, 16)), ws, op.shuffle_weight_scale(ws))
            )
        for m in rows:
            if not op.supported(m, n, k):
                continue
            x = torch.randn(m, k, device="cuda").to(torch.bfloat16)

            def base(ws_list=ws_list, x=x):
                for wsh, ws, _ in ws_list:
                    xq, xs = per_group_quant_hip(
                        x,
                        quant_dtype=dtypes.fp8,
                        group_size=32,
                        scale_type=dtypes.fp8_e8m0,
                    )
                    gemm_a8w8_blockscale(
                        xq,
                        wsh,
                        xs,
                        ws.view(dtypes.fp8_e8m0),
                        dtype=torch.bfloat16,
                        isBpreshuffled=True,
                    )

            def new(ws_list=ws_list, x=x):
                for wsh, _, wss in ws_list:
                    op.mxfp8_decode_linear(x, wsh, wss)

            b, t = device_us(base), device_us(new)
            print(
                f"| {n} x {k} | {m} | {b:.2f} | {t:.2f} | {100 * (t - b) / b:+.1f}% |",
                flush=True,
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--perf", action="store_true", help="also time the op against quant + bmm"
    )
    args = ap.parse_args()
    rc = pytest.main([__file__, "-q"])
    if (
        args.perf
        and rc == 0
        and torch.cuda.is_available()
        and get_gfx_runtime() == "gfx950"
    ):
        perf()
    sys.exit(rc)
