# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""flydsl_hgemm_fused_mxfp8_quant against a GEMM and a separate MXFP8 quantizer.

- The one launch gives the bytes of ``flydsl_hgemm`` in FP32 with the same tile and
  ``per_1x32_mx_quant_hip`` of its BF16 tail. Both agree with an FP64 product.
- Every tile stays inside its outputs when the rows, the columns and the split do not
  end on a tile, and passes on Inf and NaN like the quantizer.
- A shape outside the measured range raises.

    python op_tests/flydsl_tests/test_flydsl_hgemm_fused_mxfp8_quant.py
    python op_tests/flydsl_tests/test_flydsl_hgemm_fused_mxfp8_quant.py -m 480 2014
"""

import argparse
import itertools

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.gemm_kernels import (
    _FUSED_MXFP8_QUANT_CUS,
    _FUSED_MXFP8_QUANT_TILES,
    flydsl_hgemm,
    flydsl_hgemm_fused_mxfp8_quant,
    flydsl_hgemm_fused_mxfp8_quant_supported,
    fused_mxfp8_quant_tile,
)
from aiter.ops.flydsl.kernels.gemm_a16w16_gfx950 import gemm_a16w16_fused_mxfp8_quant
from aiter.ops.flydsl.kernels.kernels_common import ceildiv
from aiter.test_common import benchmark, checkAllclose, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx950"]
N, K, SPLIT = 2048, 5632, 512
# The last row count of each tile in one round of workgroups.
LIMITS = [
    _FUSED_MXFP8_QUANT_CUS // ceildiv(N, t["block_n"]) * t["block_m"]
    for t in _FUSED_MXFP8_QUANT_TILES
]
# Both sides of every limit, and some rows between.
ROWS = sorted({256, 480, 1340, 2014, *LIMITS, *(m + 1 for m in LIMITS[:-1])})
REFUSED = [
    (255, N, K, SPLIT),
    (LIMITS[-1] + 1, N, K, SPLIT),
    (8160, N, K, SPLIT),
    (16320, N, K, SPLIT),
    (1024, 1536, K, SPLIT),
    (1024, N, 4096, SPLIT),
    (1024, N, K, 256),
]
SENTINEL = 0xA5


def generate_inputs(m, n, k):
    """BF16 A and B whose rows differ in scale by up to 2**12, so scales vary."""
    g = torch.Generator(device="cuda").manual_seed(m)
    a, b = (
        (
            torch.randn(rows, k, generator=g)
            * torch.exp2(torch.randint(-6, 7, (rows, 1), generator=g).float())
        ).to(dtypes.bf16)
        for rows in (m, n)
    )
    a[m // 2] = 0
    return a, b


def quantize(tail):
    return aiter.per_1x32_mx_quant_hip(
        tail.to(dtypes.bf16).contiguous(),
        quant_dtype=dtypes.fp8,
        scale_type=dtypes.fp8_e8m0,
    )


def as_bytes(tensors):
    return [t.contiguous().view(torch.uint8) for t in tensors]


def assert_same_bytes(got, want, what):
    for name, x, y in zip(("head", "y", "y_scale"), as_bytes(got), as_bytes(want)):
        wrong = int((x != y).sum())
        assert wrong == 0, f"{what}: {wrong} of {y.numel()} bytes of {name} differ"


@benchmark()
def test_hgemm_fused_mxfp8_quant(m, n, k, split):
    a, b = generate_inputs(m, n, k)
    tile = fused_mxfp8_quant_tile(m, n)

    def fused(a, b):
        return flydsl_hgemm_fused_mxfp8_quant(a, b, split)

    def gemm_and_quant(a, b):
        out = flydsl_hgemm(a, b, out_dtype=torch.float32, **tile)
        return (out[:, :split], *quantize(out[:, split:]))

    candidates = {"fused": fused, "gemm + quant": gemm_and_quant}
    ref = a.double() @ b.double().T
    # The size of a sum of K products; the FP32 sums err by a small part of it.
    size = a.double().norm(dim=1)[:, None] * b.double().norm(dim=1) / k**0.5
    flops, inputs = 2 * m * n * k, (m + n) * k * 2
    outputs = m * (split * 4 + (n - split) * 33 // 32)
    ret = {"gfx": get_gfx_runtime(), "tile": f"{tile['block_m']}x{tile['block_n']}"}
    results = {}
    for name, fn in candidates.items():
        results[name], us = run_perftest(fn, a, b)
        head, y, y_scale = results[name]
        scale = y_scale.view(torch.uint8).double().sub(127).exp2()
        scale = scale.repeat_interleave(32, dim=1)
        value = torch.cat((head.double(), y.double() * scale), dim=1)
        bound = size * 2.0**-17 + torch.finfo(torch.float64).tiny
        # BF16 has 7 mantissa bits, E4M3 has 3 and a smallest step of 2**-9.
        bound[:, split:] += ref[:, split:].abs() * (2**-4 + 2**-8) + scale * 2**-10
        err = checkAllclose(
            ((value - ref) / bound).to(torch.float32),
            torch.zeros_like(ref, dtype=torch.float32),
            rtol=0,
            atol=1,
            msg=f"{name}: error over its bound",
        )
        assert err == 0, f"{name}: {err:.2%} of the elements are outside the bound"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = (inputs + outputs) / us / 1e6
        ret[f"{name} err"] = err
    assert_same_bytes(results["fused"], results["gemm + quant"], f"M={m}")
    return ret


@benchmark()
def test_tile_edges(m, n, k, split, tile):
    """One tile on a shape that ends inside it, with guard bytes around the outputs."""
    config = _FUSED_MXFP8_QUANT_TILES[tile]
    a, b = generate_inputs(m, n, k)
    a[1, 3], a[2, 5] = float("inf"), float("nan")
    pad = 4096
    sizes = (m * split * 4, m * (n - split), m * (n - split) // 32)
    rooms = [torch.full((s + 2 * pad,), SENTINEL, dtype=torch.uint8) for s in sizes]
    head, y, y_scale = (room[pad:-pad].view(m, -1) for room in rooms)
    gemm_a16w16_fused_mxfp8_quant(
        a, b.t(), head.view(torch.float32), y, y_scale, config
    )
    out = flydsl_hgemm(a, b, out_dtype=torch.float32, **config)
    want = (out[:, :split], *quantize(out[:, split:]))
    assert_same_bytes((head, y, y_scale), want, f"tile {tile}")
    outside = sum(
        int((edge != SENTINEL).sum()) for r in rooms for edge in (r[:pad], r[-pad:])
    )
    assert outside == 0, f"tile {tile} wrote {outside} bytes outside its outputs"
    return {"block": f"{config['block_m']}x{config['block_n']}", "bytes": "equal"}


@benchmark()
def test_refused(m, n, k, split):
    """No measured gain, no launch: the check says so and the function raises."""
    assert not flydsl_hgemm_fused_mxfp8_quant_supported(m, n, k, split)
    a, b = (torch.zeros(rows, k, dtype=dtypes.bf16) for rows in (m, n))
    try:
        flydsl_hgemm_fused_mxfp8_quant(a, b, split)
    except NotImplementedError:
        return {"raises": True}
    raise AssertionError(f"M={m}, N={n}, K={k}, split={split} did not raise")


def summarize(name, rows):
    aiter.logger.info(
        "%s summary (markdown):\n%s", name, pd.DataFrame(rows).to_markdown(index=False)
    )


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "flydsl_hgemm_fused_mxfp8_quant unsupported on %s; skipping",
            get_gfx_runtime(),
        )
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-m",
        "--rows",
        type=int,
        nargs="*",
        default=ROWS,
        help="""Rows of A.
        e.g.: -m 480 2014""",
    )
    args = parser.parse_args()
    if not flydsl_hgemm_fused_mxfp8_quant_supported(ROWS[0], N, K, SPLIT):
        aiter.logger.warning("the measured range needs 256 compute units; skipping")
        return
    summarize(
        "flydsl_hgemm_fused_mxfp8_quant",
        [test_hgemm_fused_mxfp8_quant(m, N, K, SPLIT) for m in args.rows],
    )
    shapes = [(70, 256, 1024, 96), (257, 2048, 1024, 544)]
    tiles = range(len(_FUSED_MXFP8_QUANT_TILES))
    summarize(
        "tile edges",
        [test_tile_edges(*s, t) for s, t in itertools.product(shapes, tiles)],
    )
    summarize("refused shapes", [test_refused(*shape) for shape in REFUSED])


if __name__ == "__main__":
    main()
