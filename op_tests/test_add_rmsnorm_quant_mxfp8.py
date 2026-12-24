# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Tests for opt-in bf16_input_quant, floor_1e30, and out_unquantized on add_rmsnorm_quant."""

import sys

import pytest
import torch

import aiter
from aiter import dtypes


def _gfx950() -> bool:
    if not torch.cuda.is_available():
        return False
    dev = torch.cuda.current_device()
    return "gfx950" in torch.cuda.get_device_properties(dev).gcnArchName


pytestmark = pytest.mark.skipif(
    not _gfx950(), reason="bf16_input_quant on add_rmsnorm_quant is gfx950 only"
)


def _ref_mxfp8_g32(y_bf16: torch.Tensor, floor_1e30: bool):
    rows, n = y_bf16.shape
    v = y_bf16.float().view(rows, n // 32, 32)
    amax = v.abs().amax(-1).clamp_min(1e-30 if floor_1e30 else 1e-10)
    bits = (amax * (1.0 / 448.0)).view(torch.int32)
    e = ((bits + 0x7FFFFF) >> 23).clamp(0 if floor_1e30 else 1, 254)
    scale = (e << 23).view(torch.float32)
    scaled = v / scale.unsqueeze(-1)
    if floor_1e30:
        scaled = scaled.clamp(-448.0, 448.0)
    return scaled.to(dtypes.fp8).view(rows, n), e.to(torch.uint8)


def _ref_add_rmsnorm(
    x: torch.Tensor, res: torch.Tensor, w: torch.Tensor, eps: float = 1e-6
):
    ro = (x.float() + res.float()).to(torch.bfloat16)
    rof = ro.float()
    rstd = torch.rsqrt((rof * rof).mean(dim=-1, keepdim=True) + eps)
    return ro, (rof * rstd * w.float()).to(torch.bfloat16)


def _alloc_outs(m: int, n: int, scale_dtype=dtypes.fp8_e8m0):
    return (
        torch.empty((m, n), dtype=dtypes.fp8, device="cuda"),
        torch.empty((m, n), dtype=torch.bfloat16, device="cuda"),
        torch.empty((m, n // 32), dtype=scale_dtype, device="cuda"),
        torch.empty((m, n), dtype=torch.bfloat16, device="cuda"),
    )


@pytest.mark.parametrize("n", [32, 96, 128, 1024, 2048, 4096, 6144, 8192])
@pytest.mark.parametrize("with_out_u", [False, True])
def test_optin_parity_and_dual_output(n: int, with_out_u: bool):
    m = 4
    g = torch.Generator(device="cuda").manual_seed(100 + n)
    x = torch.randn((m, n), dtype=torch.bfloat16, device="cuda", generator=g)
    res = torch.randn((m, n), dtype=torch.bfloat16, device="cuda", generator=g)
    w = torch.randn((n,), dtype=torch.bfloat16, device="cuda", generator=g)
    ro_ref, y_ref = _ref_add_rmsnorm(x, res, w)
    q_full = torch.full((m, n + 32), 0xAB, dtype=torch.uint8, device="cuda")
    q = q_full[:, :n].view(dtypes.fp8)
    ro = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    sc = torch.empty(
        (m, n // 32),
        dtype=torch.uint8 if with_out_u else dtypes.fp8_e8m0,
        device="cuda",
    )
    y = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
    aiter.add_rmsnorm_quant(
        q,
        x,
        res,
        ro,
        sc,
        w,
        1e-6,
        32,
        out_unquantized=y if with_out_u else None,
        bf16_input_quant=True,
        floor_1e30=True,
    )
    assert torch.equal(ro, ro_ref)
    assert (q_full[:, n:] == 0xAB).all()
    if with_out_u:
        # Quantized outputs must be bit-exact against the emitted BF16 tensor.
        torch.testing.assert_close(y, y_ref, rtol=1e-2, atol=1e-2)
        q_ref, s_ref = _ref_mxfp8_g32(y, floor_1e30=True)
        assert torch.equal(sc.view(torch.uint8), s_ref)
        assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
    else:
        q_u, ro_u, sc_u, y_u = _alloc_outs(m, n, scale_dtype=dtypes.fp8_e8m0)
        aiter.add_rmsnorm_quant(
            q_u,
            x,
            res,
            ro_u,
            sc_u,
            w,
            1e-6,
            32,
            out_unquantized=y_u,
            bf16_input_quant=True,
            floor_1e30=True,
        )
        assert torch.equal(sc.view(torch.uint8), sc_u.view(torch.uint8))
        assert torch.equal(q.view(torch.uint8), q_u.view(torch.uint8))


def test_zero_row_floor_and_negative_zero():
    n = 2048
    x = torch.zeros((2, n), dtype=torch.bfloat16, device="cuda")
    res = torch.zeros_like(x)
    x[1] = -0.0
    res[1] = -0.0
    w = torch.ones((n,), dtype=torch.bfloat16, device="cuda")
    neg_zero_row = torch.full((n,), 0x80, dtype=torch.uint8, device="cuda")
    for floor_1e30, expected_scale in ((True, 19), (False, 85)):
        q, ro, sc, y = _alloc_outs(2, n)
        aiter.add_rmsnorm_quant(
            q,
            x,
            res,
            ro,
            sc,
            w,
            1e-6,
            32,
            out_unquantized=y,
            bf16_input_quant=True,
            floor_1e30=floor_1e30,
        )
        assert (sc.view(torch.uint8) == expected_scale).all()
        assert torch.equal(q.view(torch.uint8)[1], neg_zero_row)


def test_overflow_inf_nan_parity_tds8_vs_tds16():
    # Ensures tds=16 (n=4096) matches tds=8 (n=2048) under floor_1e30=False
    # when E8M0 hits 0xFE (+Inf) or a group contains NaN (no FTZ zeroing, no clamp).
    results = {}
    for n in (2048, 4096):
        x = torch.ones((1, n), dtype=torch.bfloat16, device="cuda")
        x[0, 0] = 10.0
        x[0, 1] = 1.0
        res = torch.zeros_like(x)
        w = torch.ones((n,), dtype=torch.bfloat16, device="cuda")
        w[0] = 1e38
        w[1] = 3e38
        w[32] = float("nan")
        q, ro, sc, y = _alloc_outs(1, n)
        aiter.add_rmsnorm_quant(
            q,
            x,
            res,
            ro,
            sc,
            w,
            1e-6,
            32,
            out_unquantized=y,
            bf16_input_quant=True,
            floor_1e30=False,
        )
        qb = q.view(torch.uint8)
        sb = sc.view(torch.uint8)
        assert int(sb[0, 0].item()) == 0xFE
        assert int(qb[0, 0].item()) & 0x7F == 0x7F
        assert int(qb[0, 1].item()) != 0
        assert int(qb[0, 32].item()) & 0x7F == 0x7F
        assert int(qb[0, 33].item()) != 0
        results[n] = (
            int(sb[0, 0].item()),
            int(qb[0, 0].item()),
            int(qb[0, 1].item()),
            int(sb[0, 1].item()),
            int(qb[0, 32].item()),
            int(qb[0, 33].item()),
        )
    assert results[4096] == results[2048]


@pytest.mark.parametrize("n", [2176, 4096])
def test_alternating_pairs_tds16(n: int):
    # Catches any lo/hi pair swap in the tds=16 BF16 bit-cast path.
    pair = torch.tensor([1.0, 100.0], dtype=torch.bfloat16, device="cuda")
    x = pair.repeat(n // 2).unsqueeze(0).contiguous()
    res = torch.zeros_like(x)
    w = torch.ones((n,), dtype=torch.bfloat16, device="cuda")
    _, y_ref = _ref_add_rmsnorm(x, res, w)
    q_ref, s_ref = _ref_mxfp8_g32(y_ref, floor_1e30=True)
    q, ro, sc, y = _alloc_outs(1, n)
    aiter.add_rmsnorm_quant(
        q,
        x,
        res,
        ro,
        sc,
        w,
        1e-6,
        32,
        out_unquantized=y,
        bf16_input_quant=True,
        floor_1e30=True,
    )
    assert torch.equal(y, y_ref)
    assert torch.equal(sc.view(torch.uint8), s_ref)
    assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))


def test_empty_batch_and_guards():
    m, n = 4, 256
    x0 = torch.empty((0, n), dtype=torch.bfloat16, device="cuda")
    w = torch.ones((n,), dtype=torch.bfloat16, device="cuda")
    q0, ro0, sc0, y0 = _alloc_outs(0, n)
    aiter.add_rmsnorm_quant(
        q0,
        x0,
        x0,
        ro0,
        sc0,
        w,
        1e-6,
        32,
        out_unquantized=y0,
        bf16_input_quant=True,
        floor_1e30=True,
    )
    aiter.add_rmsnorm_quant(q0, x0, x0, ro0, sc0, w, 1e-6, 32, bf16_input_quant=True)

    # Exact in-place residual_out == residual_in and residual_out == input must still work.
    x = torch.randn((m, n), dtype=torch.bfloat16, device="cuda")
    res = torch.randn_like(x)
    q, ro, sc, y = _alloc_outs(m, n)
    ro_ref, _ = _ref_add_rmsnorm(x, res, w)
    res_inplace = res.clone()
    aiter.add_rmsnorm_quant(
        q, x, res_inplace, res_inplace, sc, w, 1e-6, 32, bf16_input_quant=True
    )
    assert torch.equal(res_inplace, ro_ref)
    x_inplace = x.clone()
    aiter.add_rmsnorm_quant(
        q, x_inplace, res, x_inplace, sc, w, 1e-6, 32, bf16_input_quant=True
    )
    assert torch.equal(x_inplace, ro_ref)

    # B2: pairwise overlap views
    overlap_storage = ro.new_empty(m * n + 16)
    ro_overlap = overlap_storage[:-16].view(m, n)
    y_overlap = overlap_storage[16:].view(m, n)
    x_overlap = overlap_storage[:-16].view(m, n)
    y_bcast = torch.empty((1, n), dtype=torch.bfloat16, device="cuda").expand(m, n)
    ro_as_w = y[0]
    # 2*m*n bytes for BF16 residual_out overlapping FP8 out / uint8 scale
    shared_u8 = torch.empty(m * n * 2 + 128, dtype=torch.uint8, device="cuda")
    ro_shared = shared_u8[: m * n * 2].view(torch.bfloat16).view(m, n)
    q_shared = shared_u8[: m * n].view(dtypes.fp8).view(m, n)
    sc_shared = shared_u8[: m * (n // 32)].view(m, n // 32)
    y_shared_q = shared_u8[: m * n * 2].view(torch.bfloat16).view(m, n)
    y_shared_q_out = shared_u8[32 : 32 + m * n].view(dtypes.fp8).view(m, n)
    y_shared_sc = shared_u8[64 : 64 + m * (n // 32)].view(m, n // 32)

    # B3: int64 dimension & stride guards
    big_m = (1 << 32) + m
    x_wrap_m = torch.empty((1, n), dtype=torch.bfloat16, device="cuda").expand(big_m, n)
    ro_wrap_m = torch.empty((1, n), dtype=torch.bfloat16, device="cuda").expand(
        big_m, n
    )
    q_wrap_m = torch.empty((1, n), dtype=dtypes.fp8, device="cuda").expand(big_m, n)
    sc_wrap_m = torch.empty((1, n // 32), dtype=dtypes.fp8_e8m0, device="cuda").expand(
        big_m, n // 32
    )
    x_m0_wide = torch.empty((0, 16384), dtype=torch.bfloat16, device="cuda")
    q_m0_wide = torch.empty((0, 16384), dtype=dtypes.fp8, device="cuda")
    sc_m0_wide = torch.empty((0, 16384 // 32), dtype=dtypes.fp8_e8m0, device="cuda")
    w_wide = torch.ones((16384,), dtype=torch.bfloat16, device="cuda")
    big_n = (1 << 32) + n
    x_m0_wrap_n = torch.empty((0, 1), dtype=torch.bfloat16, device="cuda").expand(
        0, big_n
    )
    q_m0_wrap_n = torch.empty((0, 1), dtype=dtypes.fp8, device="cuda").expand(0, big_n)
    y_short_stride = torch.as_strided(
        torch.empty((m * n,), dtype=torch.bfloat16, device="cuda"),
        (m, n),
        (n - 1, 1),
    )
    huge_stride = 1 << 31
    y_huge_stride = torch.as_strided(
        torch.empty((huge_stride + n,), dtype=torch.bfloat16, device="cuda"),
        (2, n),
        (huge_stride, 1),
    )

    # B4: 4-byte MUBUF alignment guards
    y_unaligned = torch.empty((m * n + 1,), dtype=torch.bfloat16, device="cuda")[
        1:
    ].view(m, n)
    w_unaligned = torch.empty((n + 1,), dtype=torch.bfloat16, device="cuda")[1:]
    bf16_odd_stride = torch.empty((m, n + 1), dtype=torch.bfloat16, device="cuda")[
        :, :n
    ]
    fp8_odd_stride = torch.empty((m, n + 1), dtype=dtypes.fp8, device="cuda")[:, :n]

    q_empty, ro_empty, sc_empty, _ = _alloc_outs(m, 0)
    x_empty = torch.empty((m, 0), dtype=torch.bfloat16, device="cuda")
    sc_i8 = torch.empty((m, n // 32), dtype=torch.int8, device="cuda")

    bad_cases = [
        (
            (q, x, res, ro, sc, w),
            {"bf16_input_quant": False, "floor_1e30": True},
            "floor_1e30",
        ),
        (
            (q, x, res, ro, sc, w),
            {"bf16_input_quant": False, "out_unquantized": y},
            "out_unquantized",
        ),
        # B2 overlaps
        (
            (q, x, res, ro, sc, w),
            {"bf16_input_quant": True, "out_unquantized": ro},
            "overlap",
        ),
        (
            (q, x, res, ro_overlap, sc, w),
            {"bf16_input_quant": True, "out_unquantized": y_overlap},
            "overlap",
        ),
        (
            (q, x_overlap, res, ro, sc, w),
            {"bf16_input_quant": True, "out_unquantized": y_overlap},
            "overlap",
        ),
        (
            (q, x, res, ro, sc, ro_as_w),
            {"bf16_input_quant": True, "out_unquantized": y},
            "overlap",
        ),
        (
            (y_shared_q_out, x, res, ro, sc, w),
            {"bf16_input_quant": True, "out_unquantized": y_shared_q},
            "overlap",
        ),
        (
            (q, x, res, ro, y_shared_sc, w),
            {"bf16_input_quant": True, "out_unquantized": y_shared_q},
            "overlap",
        ),
        (
            (q, x, res, ro_shared, sc, ro_shared[0]),
            {"bf16_input_quant": True},
            "overlap",
        ),
        ((q_shared, x, res, ro_shared, sc, w), {"bf16_input_quant": True}, "overlap"),
        ((q, x, res, ro_shared, sc_shared, w), {"bf16_input_quant": True}, "overlap"),
        ((q, x, y_bcast, y_bcast, sc, w), {"bf16_input_quant": True}, "stride"),
        # B3 int64 shape & stride guards
        (
            (q_wrap_m, x_wrap_m, x_wrap_m, ro_wrap_m, sc_wrap_m, w),
            {"bf16_input_quant": True},
            "row count",
        ),
        (
            (q_m0_wide, x_m0_wide, x_m0_wide, x_m0_wide, sc_m0_wide, w_wide),
            {"bf16_input_quant": True},
            "8192",
        ),
        (
            (q_m0_wrap_n, x_m0_wrap_n, x_m0_wrap_n, x_m0_wrap_n, sc0, w),
            {"bf16_input_quant": True},
            "8192",
        ),
        (
            (q, x, res, ro, sc, w),
            {"bf16_input_quant": True, "out_unquantized": y_short_stride},
            "stride",
        ),
        (
            (q[:2], x[:2], res[:2], ro[:2], sc[:2], w),
            {"bf16_input_quant": True, "out_unquantized": y_huge_stride},
            "stride",
        ),
        # B4 4-byte alignment guards
        (
            (q, x, res, ro, sc, w),
            {"bf16_input_quant": True, "out_unquantized": y_unaligned},
            "aligned",
        ),
        ((q, x, res, ro, sc, w_unaligned), {"bf16_input_quant": True}, "aligned"),
        (
            (q, x, res, ro, sc, w),
            {"bf16_input_quant": True, "out_unquantized": bf16_odd_stride},
            "aligned",
        ),
        ((fp8_odd_stride, x, res, ro, sc, w), {"bf16_input_quant": True}, "aligned"),
        # Existing guards
        (
            (q, x, res, ro, sc, w),
            {"bf16_input_quant": True, "out_unquantized": y_bcast},
            "stride",
        ),
        (
            (q_empty, x_empty, x_empty, ro_empty, sc_empty, w[:0]),
            {"bf16_input_quant": True},
            "positive hidden",
        ),
        ((q, x, res, ro, sc_i8, w), {"bf16_input_quant": True}, "e8m0 or uint8"),
        ((q, x, res, ro, sc.cpu(), w), {"bf16_input_quant": True}, "input GPU"),
        (
            (q, x, res, ro, sc, w),
            {"bf16_input_quant": True, "out_unquantized": y.cpu()},
            "input GPU",
        ),
    ]
    for args, kwargs, msg in bad_cases:
        with pytest.raises(RuntimeError, match=msg):
            aiter.add_rmsnorm_quant(*args, 1e-6, 32, **kwargs)


if __name__ == "__main__":
    if not _gfx950():
        print("add_rmsnorm_quant bf16_input_quant is gfx950 only, skipped")
        sys.exit(0)
    for n in (32, 96, 128, 1024, 2048, 4096, 6144, 8192):
        for with_out_u in (False, True):
            test_optin_parity_and_dual_output(n, with_out_u)
    test_zero_row_floor_and_negative_zero()
    test_overflow_inf_nan_parity_tds8_vs_tds16()
    for n in (2176, 4096):
        test_alternating_pairs_tds16(n)
    test_empty_batch_and_guards()
    print("test_add_rmsnorm_quant_mxfp8: ALL PASSED")
