# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""silu_and_mul_mxfp8 must equal silu_and_mul followed by a group-32 MXFP8
quant of the BF16 result, bit for bit (codes and E8M0 scales)."""

import argparse
import sys

import pytest
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.build_targets import base_gfx_arch
from aiter.jit.utils.chip_info import get_gfx_runtime

ROWS = [
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    12,
    16,
    24,
    31,
    32,
    33,
    48,
    64,
    96,
    128,
    150,
    186,
    192,
    200,
    256,
    300,
    384,
    512,
    1024,
    2048,
    4096,
    4100,
    8192,
    12288,
    16384,
]
DIMS = [2304, 32, 320, 512, 576, 1152, 1536, 4096, 4608]
LIMITS = [10.0, 0.0]


def _supported_arch() -> bool:
    if not torch.cuda.is_available():
        return False
    return base_gfx_arch(get_gfx_runtime()) in ("gfx950", "gfx1250")


pytestmark = pytest.mark.skipif(
    not _supported_arch(), reason="silu_and_mul_mxfp8 requires gfx950 or gfx1250"
)


def ref_mxfp8(mid: torch.Tensor):
    """Group-32 MXFP8 quant of BF16 values (ATOM quantize_fp8 / Mega-MHC epilogue)."""
    rows, d = mid.shape
    v = mid.float().view(rows, d // 32, 32)
    amax = v.abs().amax(-1).clamp_min(1e-10)
    inv448 = torch.tensor(1.0 / 448.0, dtype=torch.float32, device=mid.device)
    bits = (amax * inv448).view(torch.int32)
    e = ((bits + 0x7FFFFF) >> 23).clamp(1, 254)
    scale = (e << 23).view(torch.float32)
    q = (v / scale.unsqueeze(-1)).to(dtypes.fp8).view(rows, d)
    return q, e.to(torch.uint8)


def reference(c: torch.Tensor, limit: float):
    mid = torch.empty((c.shape[0], c.shape[1] // 2), dtype=c.dtype, device=c.device)
    aiter.silu_and_mul(mid, c, limit)
    return ref_mxfp8(mid)


def silu_and_mul_mxfp8(c: torch.Tensor, limit: float = 0.0):
    d = c.shape[-1] // 2
    lead = c.shape[:-1]
    out = torch.empty((*lead, d), dtype=dtypes.fp8, device=c.device)
    scale = torch.empty((*lead, d // 32), dtype=dtypes.fp8_e8m0, device=c.device)
    aiter.silu_and_mul_mxfp8(out, c, scale, limit)
    return out, scale


def gen(rows: int, d: int, seed: int, limit: float) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    row_scale = torch.exp(torch.randn(rows, 1, device="cuda", generator=g) * 1.5)
    c = torch.randn(rows, 2 * d, device="cuda", generator=g) * row_scale
    if rows > 4:
        lim = limit if limit > 0 else 10.0
        edge = torch.tensor([lim, -lim, lim * 1.5, -lim * 3], device="cuda")
        c[0].zero_()  # all-zero row: amax floor
        c[1, : min(64, 2 * d)] = edge.repeat(16)[: min(64, 2 * d)]  # at / beyond limit
        c[2] *= 1e-30  # tiny magnitudes
        c[3, :d] = -c[3, :d].abs() * 1e3  # silu ~ 0 on the gate half
    return c.to(torch.bfloat16)


def check(rows: int, d: int, seed: int, limit: float):
    c = gen(rows, d, seed, limit)
    rq, rs = reference(c, limit)
    q, s = silu_and_mul_mxfp8(c, limit)
    assert q.dtype == dtypes.fp8 and s.dtype == dtypes.fp8_e8m0
    assert q.shape == (rows, d) and s.shape == (rows, d // 32)
    nq = int((q.view(torch.uint8) != rq.view(torch.uint8)).sum())
    ns = int((s.view(torch.uint8) != rs).sum())
    return nq, ns


@pytest.mark.parametrize("limit", LIMITS)
@pytest.mark.parametrize("d", DIMS)
@pytest.mark.parametrize("rows", ROWS)
def test_silu_and_mul_mxfp8_bitwise(rows, d, limit):
    if d != 2304 and rows > 1024:
        pytest.skip("large row counts only at the V4.1 shared-expert width")
    for seed in (1, 2, 3):
        nq, ns = check(rows, d, seed * 1000 + rows, limit)
        assert (
            nq == 0 and ns == 0
        ), f"rows={rows} d={d} limit={limit} seed={seed}: {nq} codes, {ns} scales differ"


def test_silu_and_mul_mxfp8_leading_dims_and_out():
    # Caller-owned outputs with leading dims, filled with a sentinel first so
    # the comparison also shows every byte was written. The scale goes in once
    # as float8_e8m0fnu and once as a uint8 view of the same bytes.
    c = gen(24, 2304, 7, 10.0)
    rq, rs = reference(c, 10.0)
    for scale_dtype in (dtypes.fp8_e8m0, torch.uint8):
        q = torch.full((2, 12, 2304), 0x7F, dtype=torch.uint8, device="cuda")
        s = torch.full((2, 12, 72), 0xFF, dtype=torch.uint8, device="cuda")
        sv = s if scale_dtype == torch.uint8 else s.view(scale_dtype)
        aiter.silu_and_mul_mxfp8(q.view(dtypes.fp8), c.view(2, 12, 4608), sv, 10.0)
        assert torch.equal(q.view(24, 2304), rq.view(torch.uint8))
        assert torch.equal(s.view(24, 72), rs)


def test_silu_and_mul_mxfp8_rejects_bad_width():
    # d = 48 is not a multiple of 32: the op refuses it instead of launching.
    with pytest.raises(RuntimeError, match="multiple of 32"):
        silu_and_mul_mxfp8(torch.zeros(4, 96, dtype=torch.bfloat16, device="cuda"))


def test_silu_and_mul_mxfp8_rejects_bad_args():
    # Every case below has the right element counts, so only the dtype,
    # last-dim and device checks stand between it and a launch.
    c = torch.zeros(4, 128, dtype=torch.bfloat16, device="cuda")
    q = torch.empty(4, 64, dtype=dtypes.fp8, device="cuda")
    s = torch.empty(4, 2, dtype=dtypes.fp8_e8m0, device="cuda")
    bad = [
        ((q, c, torch.empty(4, 2, dtype=dtypes.fp8, device="cuda")), "scale dtype"),
        ((q, c, torch.empty(4, 2, dtype=torch.int8, device="cuda")), "scale dtype"),
        ((q, c, torch.empty(2, 4, dtype=dtypes.fp8_e8m0, device="cuda")), "scale must"),
        ((torch.empty(64, 4, dtype=dtypes.fp8, device="cuda"), c, s), "out must"),
        ((q.cpu(), c.cpu(), s.cpu()), "on a GPU"),
    ]
    for args, msg in bad:
        with pytest.raises(RuntimeError, match=msg):
            aiter.silu_and_mul_mxfp8(*args, 0.0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-d", type=int, nargs="*", default=DIMS)
    ap.add_argument("-m", type=int, nargs="*", default=ROWS)
    args = ap.parse_args()
    if not _supported_arch():
        print("silu_and_mul_mxfp8 requires gfx950 or gfx1250, skipped")
        sys.exit(0)
    test_silu_and_mul_mxfp8_leading_dims_and_out()
    test_silu_and_mul_mxfp8_rejects_bad_width()
    test_silu_and_mul_mxfp8_rejects_bad_args()
    bad = total = 0
    for limit in LIMITS:
        for d in args.d:
            for rows in args.m:
                if d != 2304 and rows > 1024:
                    continue
                for seed in (1, 2, 3):
                    nq, ns = check(rows, d, seed * 1000 + rows, limit)
                    total += 1
                    if nq or ns:
                        bad += 1
                        print(
                            f"MISMATCH rows={rows} d={d} limit={limit} seed={seed}: q {nq} s {ns}"
                        )
    print(f"silu_and_mul_mxfp8: {total} cases, {bad} mismatches")
    sys.exit(1 if bad else 0)
