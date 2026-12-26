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
DIMS = [2304, 32, 512, 1536, 4096]
LIMITS = [10.0, 0.0]


def _gfx950() -> bool:
    if not torch.cuda.is_available():
        return False
    return "gfx950" in torch.cuda.get_device_properties(0).gcnArchName


pytestmark = pytest.mark.skipif(
    not _gfx950(), reason="silu_and_mul_mxfp8 is gfx950 only"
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


def _ref_mxfp8_floor1e30(mid: torch.Tensor):
    rows, d = mid.shape
    v = mid.float().view(rows, d // 32, 32)
    amax = v.abs().amax(-1).clamp_min(1e-30)
    inv448 = torch.tensor(1.0 / 448.0, dtype=torch.float32, device=mid.device)
    bits = (amax * inv448).view(torch.int32)
    e = ((bits + 0x7FFFFF) >> 23).clamp(0, 254)
    scale = (e << 23).view(torch.float32)
    q = (v / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(dtypes.fp8).view(rows, d)
    return q, e.to(torch.uint8)


def _ref_silu_bf16r(c: torch.Tensor, limit: float, floor_1e30: bool):
    d = c.shape[-1] // 2
    g = c[:, :d]
    u = c[:, d:]
    if limit > 0.0:
        g = g.float().clamp(max=limit).to(torch.bfloat16)
        u = u.float().clamp(min=-limit, max=limit)
    gf = g.float()
    s = (gf / (1.0 + torch.exp(-gf))).to(torch.bfloat16)
    mid = (s.float() * u.float()).to(torch.bfloat16)
    return _ref_mxfp8_floor1e30(mid) if floor_1e30 else ref_mxfp8(mid)


def _run_mxfp8(
    c: torch.Tensor,
    limit: float = 0.0,
    double_bf16_round: bool = False,
    floor_1e30: bool = False,
):
    d = c.shape[-1] // 2
    lead = c.shape[:-1]
    out = torch.empty((*lead, d), dtype=dtypes.fp8, device=c.device)
    scale = torch.empty((*lead, d // 32), dtype=dtypes.fp8_e8m0, device=c.device)
    aiter.silu_and_mul_mxfp8(out, c, scale, limit, double_bf16_round, floor_1e30)
    return out, scale


def test_silu_and_mul_mxfp8_optin_flags():
    for d in (32, 256, 1536):
        for rows in (1, 4, 16):
            c = gen(rows, d, 3000 + rows + d, 0.0)
            for dbl, flr in ((False, True), (True, False), (True, True)):
                if dbl:
                    rq, rs = _ref_silu_bf16r(c, 0.0, flr)
                else:
                    mid = torch.empty((rows, d), dtype=c.dtype, device=c.device)
                    aiter.silu_and_mul(mid, c, 0.0)
                    rq, rs = _ref_mxfp8_floor1e30(mid)
                q, s = _run_mxfp8(c, 0.0, dbl, flr)
                assert torch.equal(
                    q.view(torch.uint8), rq.view(torch.uint8)
                ), f"q mismatch d={d} rows={rows} dbl={dbl} flr={flr}"
                assert torch.equal(
                    s.view(torch.uint8), rs
                ), f"s mismatch d={d} rows={rows} dbl={dbl} flr={flr}"
    z = torch.zeros(1, 64, dtype=torch.bfloat16, device="cuda")
    _, s_flr = _run_mxfp8(z, 0.0, True, True)
    _, s_def = _run_mxfp8(z, 0.0, True, False)
    assert int(s_flr.view(torch.uint8).item()) == 19
    assert int(s_def.view(torch.uint8).item()) == 85


def test_silu_and_mul_mxfp8_optin_regressions():
    # gate = -88.5 must stay finite (expf(88.5) is finite) rather than flush to -0,
    # while gate = -89.0 must flush to -0 even for large up (expf(89.0) overflows).
    for gate, expect_neg_zero in ((-88.5, False), (-89.0, True)):
        g = torch.full((1, 32), gate, dtype=torch.bfloat16, device="cuda")
        u = torch.full((1, 32), 2.0**120, dtype=torch.bfloat16, device="cuda")
        c_edge = torch.cat([g, u], dim=-1)
        rq, rs = _ref_silu_bf16r(c_edge, 0.0, True)
        q, s = _run_mxfp8(c_edge, 0.0, True, True)
        assert torch.equal(q.view(torch.uint8), rq.view(torch.uint8))
        assert torch.equal(s.view(torch.uint8), rs)
        assert (int(q.view(torch.uint8)[0, 0].item()) == 0x80) == expect_neg_zero

    # M > 65535 must avoid grid.y overflow by routing through the grid.x vec8 path.
    c_big = gen(65537, 32, 99, 0.0)
    rq, rs = _ref_silu_bf16r(c_big, 0.0, True)
    q, s = _run_mxfp8(c_big, 0.0, True, True)
    assert torch.equal(q.view(torch.uint8), rq.view(torch.uint8))
    assert torch.equal(s.view(torch.uint8), rs)

    # limit > 0 fallback (including fractional limit: up stays FP32 after clipping).
    c_lim = gen(16, 256, 77, 10.0)
    rq, rs = _ref_silu_bf16r(c_lim, 10.0, True)
    q, s = _run_mxfp8(c_lim, 10.0, True, True)
    assert torch.equal(q.view(torch.uint8), rq.view(torch.uint8))
    assert torch.equal(s.view(torch.uint8), rs)
    c_frac = torch.cat(
        [
            torch.full((1, 32), 0.9375, dtype=torch.bfloat16, device="cuda"),
            torch.full((1, 32), 16.0, dtype=torch.bfloat16, device="cuda"),
        ],
        dim=-1,
    )
    rq, rs = _ref_silu_bf16r(c_frac, 10.45, True)
    q, s = _run_mxfp8(c_frac, 10.45, True, True)
    assert torch.equal(q.view(torch.uint8), rq.view(torch.uint8))
    assert torch.equal(s.view(torch.uint8), rs)

    # Non-8B input offset fallback.
    c_off = torch.randn(1, 66, dtype=torch.bfloat16, device="cuda")[:, 1:65]
    assert c_off.data_ptr() % 8 != 0 and c_off.is_contiguous()
    rq, rs = _ref_silu_bf16r(c_off, 0.0, True)
    q, s = _run_mxfp8(c_off, 0.0, True, True)
    assert torch.equal(q.view(torch.uint8), rq.view(torch.uint8))
    assert torch.equal(s.view(torch.uint8), rs)

    # Empty batch (M = 0).
    c_empty = torch.empty((0, 64), dtype=torch.bfloat16, device="cuda")
    q, s = _run_mxfp8(c_empty, 0.0, True, True)
    assert q.shape == (0, 32) and s.shape == (0, 1)

    # Special values (+Inf, -Inf, NaN), max-E8M0 (exp=254), and +/-448 boundary.
    fmax = 3.3895313892515355e38  # max finite BF16 (0x7f7f)
    g_sp = torch.zeros((3, 32), dtype=torch.bfloat16, device="cuda")
    u_sp = torch.ones((3, 32), dtype=torch.bfloat16, device="cuda")
    g_sp[0, :6] = torch.tensor(
        [float("inf"), float("inf"), float("-inf"), float("nan"), fmax, fmax],
        dtype=torch.bfloat16,
    )
    u_sp[0, 1], u_sp[0, 5] = -1.0, -1.0
    g_sp[1, :] = float("nan")
    g_sp[2, :2], u_sp[2, 1] = 448.0, -1.0
    c_sp = torch.cat([g_sp, u_sp], dim=-1)
    q_t, s_t = _run_mxfp8(c_sp, 0.0, True, True)
    q_f, s_f = _run_mxfp8(c_sp, 0.0, True, False)
    assert q_t.view(torch.uint8)[0, :6].tolist() == [0x7E, 0xFE, 0xFE, 0xFE, 0x40, 0xC0]
    assert q_f.view(torch.uint8)[0, :6].tolist() == [0x7F, 0xFF, 0xFF, 0xFF, 0x40, 0xC0]
    assert q_t.view(torch.uint8)[1, 0].item() == 0xFE
    assert q_f.view(torch.uint8)[1, 0].item() == 0xFF
    assert q_t.view(torch.uint8)[2, :2].tolist() == [0x7E, 0xFE]
    assert q_f.view(torch.uint8)[2, :2].tolist() == [0x7E, 0xFE]
    assert s_t.view(torch.uint8)[:, 0].tolist() == [254, 19, 127]
    assert s_f.view(torch.uint8)[:, 0].tolist() == [254, 85, 127]
    c_sp_u = torch.empty((1, 66), dtype=torch.bfloat16, device="cuda")[:, 1:65]
    c_sp_u.copy_(c_sp[:1])
    q_tu, s_tu = _run_mxfp8(c_sp_u, 0.0, True, True)
    assert torch.equal(q_tu.view(torch.uint8), q_t.view(torch.uint8)[:1])
    assert torch.equal(s_tu.view(torch.uint8), s_t.view(torch.uint8)[:1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-d", type=int, nargs="*", default=DIMS)
    ap.add_argument("-m", type=int, nargs="*", default=ROWS)
    args = ap.parse_args()
    if not _gfx950():
        print("silu_and_mul_mxfp8 is gfx950 only, skipped")
        sys.exit(0)
    test_silu_and_mul_mxfp8_leading_dims_and_out()
    test_silu_and_mul_mxfp8_rejects_bad_width()
    test_silu_and_mul_mxfp8_rejects_bad_args()
    test_silu_and_mul_mxfp8_optin_flags()
    test_silu_and_mul_mxfp8_optin_regressions()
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
