# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Correctness & performance test for standalone FlyDSL fused SP short convolution.

Usage:
    # Single-GPU (world=1, zero-IPC) correctness + benchmark table:
    python3 op_tests/test_flydsl_sp_short_conv.py

    # Multi-GPU (EP/SP IPC halo + mutated CUDAGraph wraps):
    python3 -m torch.distributed.run --standalone --nproc-per-node=4 \
        op_tests/test_flydsl_sp_short_conv.py
"""

from __future__ import annotations

import argparse
import itertools
import os

import pandas as pd
import torch
import torch.distributed as dist

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark, checkAllclose, run_perftest

SUPPORTED_GFX = ["gfx950"]
CONV_WIDTH = 4
HALO_ROWS = 3
PAD_SLOT_ID = -1


def run_torch(
    x: torch.Tensor,
    weight: torch.Tensor,
    cache_in: torch.Tensor,
    qsl: torch.Tensor,
    cache_indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    *,
    attention: torch.Tensor | None = None,
    partial: torch.Tensor | None = None,
    track_rows: torch.Tensor | None = None,
    track_mask: torch.Tensor | None = None,
    owned: torch.Tensor | None = None,
    use_residual: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP32 reference oracle with exact BF16 rounding boundaries."""
    T, hidden = x.shape
    B = int(cache_indices.shape[0])
    w_bf16 = weight.to(torch.bfloat16).float()
    scale = float(
        torch.tensor(
            (CONV_WIDTH + int(use_residual)) ** -0.5, dtype=torch.float32
        ).item()
    )
    out_dtype = (
        partial.dtype
        if (attention is not None and partial is not None)
        else torch.bfloat16
    )
    out = torch.empty((T, hidden), dtype=out_dtype, device=x.device)
    xf = x.float()
    cf = cache_in.float()

    has_track = track_rows is not None
    m_slots = 2 * B if has_track else B
    next_state = torch.zeros(
        (m_slots, HALO_ROWS, hidden), dtype=torch.bfloat16, device=x.device
    )

    for bi in range(B):
        s = int(qsl[bi].item())
        e = int(qsl[bi + 1].item())
        slot = int(cache_indices[bi].item())
        his = bool(has_initial_state[bi].item())
        has_cache = his and (slot > 0)
        for r in range(s, e):
            acc = torch.zeros(hidden, dtype=torch.float32, device=x.device)
            for tap in range(CONV_WIDTH):
                lag = CONV_WIDTH - 1 - tap
                src = r - lag
                if src >= s:
                    val = xf[src]
                elif has_cache:
                    val = cf[slot, src - s + HALO_ROWS]
                else:
                    val = torch.zeros(hidden, dtype=torch.float32, device=x.device)
                acc = torch.addcmul(acc, val, w_bf16[:, tap])
            if use_residual:
                acc = acc + xf[r]
            acc = acc * scale
            y_bf = acc.to(torch.bfloat16)
            if attention is None:
                out[r] = y_bf
            elif partial is None:
                out[r] = (attention[r].float() + y_bf.float()).to(torch.bfloat16)
            else:
                tot = (
                    torch.zeros(hidden, dtype=torch.float32, device=x.device)
                    + partial[r].float()
                    + attention[r].float()
                    + y_bf.float()
                )
                out[r] = tot.to(out_dtype)

        qlen = e - s
        is_own = True if owned is None else bool(owned[bi].item())
        if is_own and slot >= 0 and qlen > 0:
            for wi in range(HALO_ROWS):
                if qlen >= HALO_ROWS - wi:
                    next_state[bi, wi] = x[e - HALO_ROWS + wi]
                elif his:
                    next_state[bi, wi] = cache_in[slot, wi + qlen]
                else:
                    next_state[bi, wi].zero_()

    if has_track and track_mask is not None:
        for bi in range(B):
            is_own = True if owned is None else bool(owned[B + bi].item())
            if is_own and bool(track_mask[bi].item()):
                for wi in range(HALO_ROWS):
                    next_state[B + bi, wi] = x[int(track_rows[bi, wi].item())]

    return out, next_state


def _build_metadata(
    seq_lens: list[int],
    has_init: list[bool],
    slots: list[int],
    device: torch.device,
    *,
    ci_dtype: torch.dtype = torch.int32,
):
    offsets = [0]
    for ln in seq_lens:
        offsets.append(offsets[-1] + ln)
    qsl = torch.tensor(offsets, dtype=torch.int32, device=device)
    si_list = []
    for bi, ln in enumerate(seq_lens):
        si_list.extend([bi] * ln)
    si = torch.tensor(si_list, dtype=torch.int32, device=device)
    cache_indices = torch.tensor(slots, dtype=ci_dtype, device=device)
    has_initial_state = torch.tensor(has_init, dtype=torch.bool, device=device)
    return {
        "qsl": qsl,
        "si": si,
        "cache_indices": cache_indices,
        "has_initial_state": has_initial_state,
    }


def _assert_next_state(
    ns: torch.Tensor,
    ref_ns: torch.Tensor,
    owned: torch.Tensor,
    track_rows: torch.Tensor | None,
    track_mask: torch.Tensor | None,
    label: str,
) -> None:
    B = owned.shape[0] // 2 if track_rows is not None else owned.shape[0]
    eos_written = owned[:B].bool()
    if track_rows is not None and track_mask is not None:
        trk_written = owned[B:].bool() & track_mask.bool()
        write_mask = torch.cat([eos_written, trk_written])
    else:
        write_mask = eos_written

    if write_mask.any():
        assert not torch.isnan(
            ns[write_mask]
        ).any(), f"{label}: NaN in written next_state slots"
        err_ns = checkAllclose(
            ref_ns[write_mask].to(dtypes.fp32),
            ns[write_mask].to(dtypes.fp32),
            rtol=0.0,
            atol=0.0,
            msg=f"{label} next_state",
        )
        assert err_ns == 0, f"{label}: next_state mismatch {err_ns:.4%}"
    if (~write_mask).any():
        assert torch.isnan(
            ns[~write_mask]
        ).all(), f"{label}: untouched next_state slots must remain NaN"


def _expect_value_error(fn, label: str) -> None:
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"Expected ValueError for {label}")


def _verify_edge_cases(device: torch.device) -> None:
    """Deterministic + random edge-case checks on 1 GPU (world=1, zero-IPC)."""
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

    from aiter.ops.flydsl import sp_fused_sconv
    from aiter.ops.flydsl.kernels.sp_short_conv import select_grid_x

    # select_grid_x invariants.
    assert select_grid_x(512, 9728, world=4) >= 20
    assert select_grid_x(1, 512, world=1) >= 18

    def _run_and_check(
        label: str,
        x_in: torch.Tensor,
        w_in: torch.Tensor,
        c_in: torch.Tensor,
        meta: dict[str, torch.Tensor],
        own: torch.Tensor,
        *,
        attention: torch.Tensor | None = None,
        partial: torch.Tensor | None = None,
        track_rows: torch.Tensor | None = None,
        track_mask: torch.Tensor | None = None,
        use_residual: bool = True,
        prealloc_out: bool = True,
    ) -> torch.Tensor:
        T_loc, D_loc = x_in.shape
        out_dt = (
            partial.dtype
            if (attention is not None and partial is not None)
            else torch.bfloat16
        )
        out_buf = (
            torch.full((T_loc, D_loc), float("nan"), dtype=out_dt, device=device)
            if prealloc_out
            else None
        )
        ns = torch.full(
            (len(own), HALO_ROWS, D_loc),
            float("nan"),
            dtype=torch.bfloat16,
            device=device,
        )
        c_before = c_in.clone()
        got_y = sp_fused_sconv(
            x_in,
            w_in,
            c_in,
            ns,
            si=meta["si"],
            query_start_loc=meta["qsl"],
            cache_indices=meta["cache_indices"],
            has_initial_state=meta["has_initial_state"],
            owned=own,
            valid_rows=T_loc,
            attention=attention,
            partial=partial,
            track_rows=track_rows,
            track_mask=track_mask,
            use_residual=use_residual,
            out=out_buf,
        )
        torch.cuda.synchronize(device)
        assert torch.equal(c_in, c_before), f"{label}: sconv_cache mutated!"
        assert not torch.isnan(got_y).any(), f"{label}: NaN in output"
        ref_y, ref_ns = run_torch(
            x_in,
            w_in,
            c_in,
            meta["qsl"],
            meta["cache_indices"],
            meta["has_initial_state"],
            attention=attention,
            partial=partial,
            track_rows=track_rows,
            track_mask=track_mask,
            owned=own,
            use_residual=use_residual,
        )
        err_y = checkAllclose(
            ref_y.to(dtypes.fp32),
            got_y.to(dtypes.fp32),
            rtol=1e-2,
            atol=1e-2,
            msg=f"{label} output",
        )
        assert err_y == 0, f"{label}: output mismatch {err_y:.4%}"
        _assert_next_state(ns, ref_ns, own, track_rows, track_mask, label)
        if attention is not None and partial is None and D_loc > 1000:
            # Verify -0.0 (0x8000) signbit is genuinely produced and preserved on ch 1000.
            ref_bits = ref_y[:, 1000].view(torch.uint16)
            assert (
                ref_bits == 0x8000
            ).all(), f"{label}: reference did not produce -0.0 on ch 1000"
            assert torch.equal(
                got_y[:, 1000].view(torch.uint16), ref_bits
            ), f"{label}: -0.0 signbit lost"
        return got_y

    D = 4608
    # Sequence lengths 0, 1, 2, 3, 4 + long resumed sequence, slot=-1/-2, reserved slot=0.
    seq_lens = [0, 1, 1, 2, 2, 3, 3, 4, 257, 1, 2, 0]
    has_init = [
        False,
        True,
        False,
        True,
        False,
        True,
        False,
        True,
        True,
        True,
        False,
        False,
    ]
    slots = [0, 2, 3, 4, 5, 6, 7, 8, 9, 0, -2, PAD_SLOT_ID]
    T = sum(seq_lens)
    B = len(seq_lens)

    g = torch.Generator(device=device).manual_seed(17)
    # Mix structured ramps and random values to expose indexing & tap-order mistakes.
    ramp = (
        torch.arange(T, device=device, dtype=torch.float32)[:, None] * 0.013
        + torch.arange(D, device=device, dtype=torch.float32)[None, :] * 0.0007
    )
    x = (
        torch.sin(ramp) * 0.5 + torch.randn((T, D), generator=g, device=device) * 0.2
    ).bfloat16()
    attn = (torch.randn((T, D), generator=g, device=device) * 0.4).bfloat16()
    part_bf16 = (torch.randn((T, D), generator=g, device=device) * 0.4).bfloat16()
    part_fp32 = torch.randn((T, D), generator=g, device=device) * 0.4
    w_bf16 = (torch.randn((D, CONV_WIDTH), generator=g, device=device) * 0.3).bfloat16()
    w_fp32 = torch.randn((D, CONV_WIDTH), generator=g, device=device) * 0.3
    cache = (
        torch.randn((32, HALO_ROWS, D), generator=g, device=device) * 0.3
    ).bfloat16()

    # Signed -0.0 preservation check on channel 1000 (4-tap conv underflows to -0.0 in bf16).
    attn[:, 1000] = -0.0
    part_bf16[:, 1000] = -0.0
    part_fp32[:, 1000] = -0.0
    w_bf16[1000] = 1e-20
    x[:, 1000] = -1e-25
    cache[:, :, 1000] = -1e-25

    trows = torch.zeros((B, HALO_ROWS), dtype=torch.int64, device=device)
    trows[3] = torch.tensor([1, 2, 3], dtype=torch.int64, device=device)
    trows[8] = torch.tensor([100, 101, 102], dtype=torch.int64, device=device)
    tmask_active = torch.zeros(B, dtype=torch.bool, device=device)
    tmask_active[3] = True
    tmask_active[8] = True
    tmask_inert = torch.zeros(B, dtype=torch.bool, device=device)
    owned_2b = torch.ones(2 * B, dtype=torch.bool, device=device)
    owned_partial = torch.ones(2 * B, dtype=torch.bool, device=device)
    owned_partial[1] = False
    owned_partial[8] = False
    owned_partial[B + 3] = False  # track_mask[3]=True but owned[B+3]=False -> NaN
    owned_partial[B + 2] = True  # track_mask[2]=False -> NaN

    # Strided non-contiguous sconv_cache check.
    pool = (
        torch.randn((32, 4, HALO_ROWS, D), generator=g, device=device) * 0.3
    ).bfloat16()
    strided_cache = pool[:, 2]
    assert not strided_cache.is_contiguous()
    assert strided_cache.stride(0) == 4 * HALO_ROWS * D

    cases = [
        (
            "epilogue0_plain_fp32w",
            None,
            None,
            w_fp32,
            None,
            None,
            torch.int32,
            torch.ones(B, dtype=torch.bool, device=device),
            True,
            cache,
        ),
        (
            "epilogue1_bf16_active_track",
            attn,
            part_bf16,
            w_bf16,
            trows,
            tmask_active,
            torch.int32,
            owned_2b,
            True,
            cache,
        ),
        (
            "epilogue1_fp32_ci64_partial_owned",
            attn,
            part_fp32,
            w_bf16,
            trows,
            tmask_active,
            torch.int64,
            owned_partial,
            True,
            cache,
        ),
        (
            "epilogue2_boundary_inert_track_no_res",
            attn,
            None,
            w_bf16,
            trows,
            tmask_inert,
            torch.int32,
            owned_2b,
            False,
            cache,
        ),
        (
            "epilogue1_strided_cache",
            attn,
            part_bf16,
            w_bf16,
            trows,
            tmask_active,
            torch.int32,
            owned_partial,
            True,
            strided_cache,
        ),
    ]
    for (
        label,
        a_arg,
        p_arg,
        w_arg,
        tr_arg,
        tm_arg,
        ci_dt,
        own,
        use_res,
        cache_arg,
    ) in cases:
        m = _build_metadata(seq_lens, has_init, slots, device, ci_dtype=ci_dt)
        _run_and_check(
            label,
            x,
            w_arg,
            cache_arg,
            m,
            own,
            attention=a_arg,
            partial=p_arg,
            track_rows=tr_arg,
            track_mask=tm_arg,
            use_residual=use_res,
        )

    # Dedicated negative cache_indices < -1 (ci=-2) with his=True & qlen=1 check.
    _run_and_check(
        "neg_ci_lt_minus1",
        (torch.randn((3, D), generator=g, device=device) * 0.4).bfloat16(),
        w_bf16,
        cache,
        _build_metadata([1, 2], [True, True], [-2, 3], device),
        torch.ones(2, dtype=torch.bool, device=device),
    )

    # Non-multiple-of-512 model_dim (D=520) with epilogue=1, partial_fp32=False/True, weight_fp32=True, has_track=True.
    D_odd = 520
    seq_odd = [0, 1, 3, 25, 2]
    T_odd, B_odd = sum(seq_odd), len(seq_odd)
    m_odd = _build_metadata(
        seq_odd, [False, True, False, True, True], [0, 2, -2, 4, PAD_SLOT_ID], device
    )
    x_odd = (torch.randn((T_odd, D_odd), generator=g, device=device) * 0.4).bfloat16()
    a_odd = (torch.randn((T_odd, D_odd), generator=g, device=device) * 0.4).bfloat16()
    p_odd_bf16 = (
        torch.randn((T_odd, D_odd), generator=g, device=device) * 0.4
    ).bfloat16()
    p_odd_fp32 = torch.randn((T_odd, D_odd), generator=g, device=device) * 0.4
    w_odd_fp32 = torch.randn((D_odd, CONV_WIDTH), generator=g, device=device) * 0.3
    c_odd = (
        torch.randn((16, HALO_ROWS, D_odd), generator=g, device=device) * 0.3
    ).bfloat16()
    tr_odd = torch.zeros((B_odd, HALO_ROWS), dtype=torch.int64, device=device)
    tr_odd[3] = torch.tensor([10, 11, 12], dtype=torch.int64, device=device)
    tm_odd = torch.zeros(B_odd, dtype=torch.bool, device=device)
    tm_odd[3] = True
    own_odd = torch.ones(2 * B_odd, dtype=torch.bool, device=device)
    own_odd[1] = False
    for p_label, p_odd in [("D520_pf0", p_odd_bf16), ("D520_pf1", p_odd_fp32)]:
        _run_and_check(
            p_label,
            x_odd,
            w_odd_fp32,
            c_odd,
            m_odd,
            own_odd,
            attention=a_odd,
            partial=p_odd,
            track_rows=tr_odd,
            track_mask=tm_odd,
        )

    # Large 4096-row resumed sequence immutability & out=None check.
    _run_and_check(
        "4096_big",
        (torch.randn((4096, D), generator=g, device=device) * 0.4).bfloat16(),
        w_bf16,
        cache,
        _build_metadata([4096], [True], [5], device),
        torch.ones(1, dtype=torch.bool, device=device),
        attention=(torch.randn((4096, D), generator=g, device=device) * 0.4).bfloat16(),
        partial=(torch.randn((4096, D), generator=g, device=device) * 0.4).bfloat16(),
        prealloc_out=False,
    )

    # FakeTensorMode tracing check.
    with FakeTensorMode():
        fx_y = sp_fused_sconv(
            torch.empty((16, D), dtype=torch.bfloat16, device=device),
            torch.empty((D, CONV_WIDTH), dtype=torch.bfloat16, device=device),
            torch.empty((4, HALO_ROWS, D), dtype=torch.bfloat16, device=device),
            torch.empty((1, HALO_ROWS, D), dtype=torch.bfloat16, device=device),
            si=torch.empty((16,), dtype=torch.int32, device=device),
            query_start_loc=torch.empty((2,), dtype=torch.int32, device=device),
            cache_indices=torch.empty((1,), dtype=torch.int32, device=device),
            has_initial_state=torch.empty((1,), dtype=torch.bool, device=device),
            owned=torch.empty((1,), dtype=torch.bool, device=device),
            valid_rows=16,
        )
        assert isinstance(fx_y, FakeTensor)
        assert fx_y.shape == (16, D) and fx_y.dtype == torch.bfloat16

    # Focused host-validation checks.
    m0 = _build_metadata(seq_lens, has_init, slots, device)
    ns_val = torch.empty((B, HALO_ROWS, D), dtype=torch.bfloat16, device=device)
    base_kw = {
        "si": m0["si"],
        "query_start_loc": m0["qsl"],
        "cache_indices": m0["cache_indices"],
        "has_initial_state": m0["has_initial_state"],
        "owned": torch.ones(B, dtype=torch.bool, device=device),
        "valid_rows": T,
    }
    bad_cases: list[tuple[str, dict[str, torch.Tensor], dict[str, object]]] = [
        ("si wrong dtype", {}, {"si": m0["si"].long()}),
        ("query_start_loc wrong dtype", {}, {"query_start_loc": m0["qsl"].long()}),
        (
            "cache_indices wrong dtype",
            {},
            {"cache_indices": m0["cache_indices"].to(torch.int16)},
        ),
        (
            "owned len B with track_rows",
            {
                "ns": torch.empty(
                    (2 * B, HALO_ROWS, D), dtype=torch.bfloat16, device=device
                )
            },
            {"track_rows": trows, "track_mask": tmask_active},
        ),
        ("non-contiguous weight_2d", {"w": w_bf16.t().contiguous().t()}, {}),
        (
            "non-contiguous attention",
            {},
            {"attention": torch.empty((D, T), dtype=torch.bfloat16, device=device).t()},
        ),
        (
            "non-contiguous si",
            {},
            {"si": torch.zeros(2 * T, dtype=torch.int32, device=device)[::2]},
        ),
        ("out aliases x_win", {}, {"out": x}),
        ("next_state overlaps sconv_cache", {"ns": cache[:B]}, {}),
        (
            "sconv_cache stride(1) < D",
            {
                "c": torch.as_strided(
                    cache, (2, HALO_ROWS, D), (HALO_ROWS * D, D // 2, 1)
                )
            },
            {},
        ),
        (
            "sconv_cache unaligned stride(1)",
            {
                "c": torch.as_strided(
                    cache, (2, HALO_ROWS, D), (HALO_ROWS * (D + 4), D + 4, 1)
                )
            },
            {},
        ),
        ("world=1 valid_rows=0", {}, {"valid_rows": 0}),
        ("world=1 valid_rows=T-1", {}, {"valid_rows": T - 1}),
        (
            "zero batch on non-empty window",
            {"ns": torch.empty((0, HALO_ROWS, D), dtype=torch.bfloat16, device=device)},
            {
                "query_start_loc": torch.zeros(1, dtype=torch.int32, device=device),
                "cache_indices": torch.empty(0, dtype=torch.int32, device=device),
                "has_initial_state": torch.empty(0, dtype=torch.bool, device=device),
                "owned": torch.empty(0, dtype=torch.bool, device=device),
            },
        ),
        (
            "next_state overlaps x_win",
            {"ns": x[: B * HALO_ROWS].view(B, HALO_ROWS, D)},
            {},
        ),
        (
            "next_state overlaps out",
            {"ns": cache[:B]},
            {"c": torch.empty((2, HALO_ROWS, D), dtype=torch.bfloat16, device=device)},
        ),
        (
            "out overlaps sconv_cache",
            {
                "c": torch.empty(
                    ((T + HALO_ROWS - 1) // HALO_ROWS + 1, HALO_ROWS, D),
                    dtype=torch.bfloat16,
                    device=device,
                )
            },
            {},
        ),
        (
            "unaligned weight_2d base pointer",
            {
                "w": torch.empty(
                    D * CONV_WIDTH + 1, dtype=torch.bfloat16, device=device
                )[1:].view(D, CONV_WIDTH)
            },
            {},
        ),
        (
            "unaligned sconv_cache base pointer",
            {
                "c": torch.empty(
                    2 * HALO_ROWS * D + 1, dtype=torch.bfloat16, device=device
                )[1:].view(2, HALO_ROWS, D)
            },
            {},
        ),
    ]
    # Replace placeholder overlap cases with exact overlapping views.
    out_ov = torch.empty((T, D), dtype=torch.bfloat16, device=device)
    big_c = torch.empty(
        ((T + HALO_ROWS - 1) // HALO_ROWS + 1, HALO_ROWS, D),
        dtype=torch.bfloat16,
        device=device,
    )
    bad_cases[-4] = (
        "next_state overlaps out",
        {"ns": out_ov[: B * HALO_ROWS].view(B, HALO_ROWS, D)},
        {"out": out_ov},
    )
    bad_cases[-3] = (
        "out overlaps sconv_cache",
        {"c": big_c},
        {"out": big_c.view(-1, D)[:T]},
    )
    for desc, pos_ov, kw_ov in bad_cases:
        _expect_value_error(
            lambda p=pos_ov, k=kw_ov: sp_fused_sconv(
                p.get("x", x),
                p.get("w", w_bf16),
                p.get("c", cache),
                p.get("ns", ns_val),
                **{**base_kw, **k},
            ),
            desc,
        )


@benchmark()
def test_sp_short_conv(rows: int, dim: int, epilogue: int, track: str):
    from aiter.ops.flydsl.sp_short_conv import sp_fused_sconv

    device = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=device).manual_seed(100 + rows + epilogue)
    n_rows = rows + HALO_ROWS
    seq_lens = [n_rows // 2, n_rows - n_rows // 2]
    B = len(seq_lens)
    meta = _build_metadata(seq_lens, [True, False], [2, 4], device)

    x = (torch.randn((n_rows, dim), generator=g, device=device) * 0.5).bfloat16()
    w = (torch.randn((dim, CONV_WIDTH), generator=g, device=device) * 0.25).bfloat16()
    cache = (
        torch.randn((32, HALO_ROWS, dim), generator=g, device=device) * 0.25
    ).bfloat16()
    attn = (
        (torch.randn((n_rows, dim), generator=g, device=device) * 0.5).bfloat16()
        if epilogue != 0
        else None
    )
    partial = (
        (torch.randn((n_rows, dim), generator=g, device=device) * 0.5).bfloat16()
        if epilogue == 1
        else None
    )
    r0 = min(10, max(0, n_rows - HALO_ROWS))
    r1 = max(0, n_rows - HALO_ROWS - 1)
    trows = torch.tensor(
        [[r0, r0 + 1, r0 + 2], [r1, r1 + 1, r1 + 2]],
        dtype=torch.int64,
        device=device,
    )
    tmask = torch.full((B,), track == "active", dtype=torch.bool, device=device)
    owned = torch.ones(2 * B, dtype=torch.bool, device=device)
    next_state = torch.full(
        (2 * B, HALO_ROWS, dim), float("nan"), dtype=torch.bfloat16, device=device
    )
    out = torch.full((n_rows, dim), float("nan"), dtype=torch.bfloat16, device=device)

    ref_y, ref_ns = run_torch(
        x,
        w,
        cache,
        meta["qsl"],
        meta["cache_indices"],
        meta["has_initial_state"],
        attention=attn,
        partial=partial,
        track_rows=trows,
        track_mask=tmask,
        owned=owned,
    )

    def _call(x_, w_, cache_, ns_, attn_, partial_, out_):
        return sp_fused_sconv(
            x_,
            w_,
            cache_,
            ns_,
            si=meta["si"],
            query_start_loc=meta["qsl"],
            cache_indices=meta["cache_indices"],
            has_initial_state=meta["has_initial_state"],
            owned=owned,
            valid_rows=n_rows,
            attention=attn_,
            partial=partial_,
            track_rows=trows,
            track_mask=tmask,
            out=out_,
        )

    candidates = {"flydsl": _call}

    # 4-tap FMA (8 FLOPs) + residual add (1) + scale mul (1) + epilogue adds (0/1/2).
    flops_per_elem = 10 + (0 if epilogue == 0 else 2 if epilogue == 1 else 1)
    flops = n_rows * dim * flops_per_elem
    n_tensors = 2 if epilogue == 0 else (4 if epilogue == 1 else 3)
    nbytes = n_rows * dim * 2 * n_tensors
    num_rotate = max(2, min(64, (600 * 1024 * 1024) // max(1, nbytes)))

    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        # Explicit NaN-sentinel correctness call before rotating performance copies.
        got = fn(x, w, cache, next_state, attn, partial, out)
        torch.cuda.synchronize(device)
        assert not torch.isnan(got).any(), f"{name}: NaN in output rows={rows} D={dim}"
        err = checkAllclose(
            ref_y.to(dtypes.fp32),
            got.to(dtypes.fp32),
            rtol=1e-2,
            atol=1e-2,
            msg=f"{name}: sp_short_conv rows={rows} D={dim} epi={epilogue}",
        )
        assert err == 0, f"{name}: {err:.4%} mismatch on output"
        _assert_next_state(
            next_state,
            ref_ns,
            owned,
            trows,
            tmask,
            f"{name} rows={rows} D={dim} epi={epilogue} track={track}",
        )

        _, us = run_perftest(
            fn,
            x,
            w,
            cache,
            next_state,
            attn,
            partial,
            out,
            num_rotate_args=num_rotate,
        )
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


def _run_dist_sp_verification() -> None:
    """Multi-GPU SP IPC verification: halo exchange, T%W!=0, S=3, and 10x CUDAGraph wraps."""
    from aiter.ops.flydsl.sp_short_conv import SpHaloContext, sp_fused_sconv

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", rank)))
    torch.cuda.set_device(dev)
    dist.init_process_group("nccl", device_id=dev)
    gloo = dist.new_group(backend="gloo")

    D = 4608
    blk_start = 0 if rank == 0 else HALO_ROWS

    def _fill_rank_x(x_dst: torch.Tensor, x_src: torch.Tensor, S_loc: int) -> None:
        # Leave incoming halo rows as NaN to prove IPC halo exchange populates them.
        x_dst.fill_(float("nan"))
        x_dst[blk_start : blk_start + S_loc].copy_(
            x_src[rank * S_loc : (rank + 1) * S_loc]
        )

    def _check_rank_out(
        out_win: torch.Tensor,
        ref_y: torch.Tensor,
        ns_local: torch.Tensor,
        ref_ns: torch.Tensor,
        write_mask: torch.Tensor,
        S_loc: int,
        T_loc: int,
        label: str,
    ) -> None:
        assert not torch.isnan(out_win).any(), f"{label} rank {rank}: NaN in out"
        lo, hi = rank * S_loc, min((rank + 1) * S_loc, T_loc)
        err_blk = checkAllclose(
            ref_y[lo:hi].float(),
            out_win[blk_start : blk_start + (hi - lo)].float(),
            rtol=1e-2,
            atol=1e-2,
        )
        assert err_blk == 0, f"{label} rank {rank}: block err={err_blk}"
        if (~write_mask).any():
            assert torch.isnan(
                ns_local[~write_mask]
            ).all(), f"{label} rank {rank}: untouched next_state overwritten"
        if write_mask.any():
            assert not torch.isnan(
                ns_local[write_mask]
            ).any(), f"{label} rank {rank}: NaN in written next_state"
            err_loc = checkAllclose(
                ref_ns[write_mask].float(),
                ns_local[write_mask].float(),
                rtol=0.0,
                atol=0.0,
            )
            assert err_loc == 0, f"{label} rank {rank}: local next_state err={err_loc}"

    def _make_single_seq_win(S_loc: int):
        T_loc = S_loc * world
        win_loc = S_loc + HALO_ROWS
        off_loc = 0 if rank == 0 else rank * S_loc - HALO_ROWS
        meta_loc = _build_metadata([T_loc], [True], [3], dev)
        qsl_loc = (meta_loc["qsl"] - off_loc).clamp(0, win_loc).to(torch.int32)
        si_loc = meta_loc["si"][off_loc : off_loc + win_loc]
        own_loc = torch.tensor([rank == world - 1], dtype=torch.bool, device=dev)
        return T_loc, win_loc, off_loc, meta_loc, qsl_loc, si_loc, own_loc

    ctx = SpHaloContext(dist.group.WORLD, model_dim=D, device=dev)
    try:
        # 1. T=1001 (S=251, T%4!=0, S%32!=0), lens 0..4, BOS/EOS at shard boundaries +-1..3,
        #    active boundary-straddling track, slot=0/-1, and minimum shard S=3.
        for case_name, seq_lens, has_init, slots, trows_g, tmask_l, epi in [
            (
                "T1001_non_boundary",
                [248, 1, 1, 2, 0, 2, 3, 4, 240, 1, 1, 3, 245, 4, 0, 246],
                [
                    True,
                    True,
                    False,
                    True,
                    False,
                    False,
                    True,
                    False,
                    True,
                    True,
                    True,
                    False,
                    True,
                    True,
                    False,
                    True,
                ],
                [2, 3, 4, 5, 0, 6, 7, 8, 9, 10, 11, 12, 13, 14, -1, 15],
                [[246, 247, 248]]
                + [[0, 0, 0]] * 2
                + [[249, 250, 251]]
                + [[0, 0, 0]] * 9
                + [[751, 752, 753]]
                + [[0, 0, 0]] * 2,
                [True, False, False, True] + [False] * 9 + [True, False, False],
                1,
            ),
            (
                "T12_min_shard_S3_boundary",
                [5, 2, 1, 4],
                [True, True, True, False],
                [3, 5, 7, 9],
                [[1, 2, 3], [0, 0, 0], [0, 0, 0], [8, 9, 10]],
                [True, False, False, True],
                2,
            ),
        ]:
            T = sum(seq_lens)
            B = len(seq_lens)
            S = -(-T // world)
            offset = 0 if rank == 0 else rank * S - HALO_ROWS
            win_rows = S + HALO_ROWS
            padded = S * world

            g = torch.Generator(device=dev).manual_seed(500 + T)
            x_full = (torch.randn((T, D), generator=g, device=dev) * 0.5).bfloat16()
            a_full = (torch.randn((T, D), generator=g, device=dev) * 0.5).bfloat16()
            p_full = (torch.randn((T, D), generator=g, device=dev) * 0.5).bfloat16()
            w = (torch.randn((D, CONV_WIDTH), generator=g, device=dev) * 0.3).bfloat16()
            cache = (
                torch.randn((32, HALO_ROWS, D), generator=g, device=dev) * 0.3
            ).bfloat16()

            meta_full = _build_metadata(seq_lens, has_init, slots, dev)
            trows_t = torch.tensor(trows_g, dtype=torch.int64, device=dev)
            tmask_t = torch.tensor(tmask_l, dtype=torch.bool, device=dev)
            ref_y_full, ref_ns_full = run_torch(
                x_full,
                w,
                cache,
                meta_full["qsl"],
                meta_full["cache_indices"],
                meta_full["has_initial_state"],
                attention=a_full,
                partial=p_full if epi == 1 else None,
                track_rows=trows_t,
                track_mask=tmask_t,
            )

            # Build per-rank window metadata (pad T -> S*W extending last seq).
            x_pad = torch.nn.functional.pad(x_full, (0, 0, 0, padded - T))
            a_pad = torch.nn.functional.pad(a_full, (0, 0, 0, padded - T))
            p_pad = torch.nn.functional.pad(p_full, (0, 0, 0, padded - T))
            si_pad = torch.cat(
                [meta_full["si"], meta_full["si"][-1:].expand(padded - T)]
            )
            qsl_win = (meta_full["qsl"] - offset).clamp(0, win_rows).to(torch.int32)
            si_win = si_pad[offset : offset + win_rows]
            trows_win = (trows_t - offset).clamp(0, win_rows - 1)

            qsl_l = meta_full["qsl"].long()
            seq_owned = (((qsl_l[1:] - 1) // S) == rank) & (
                (qsl_l[1:] - qsl_l[:-1]) > 0
            )
            trk_owned = ((trows_t[:, -1] // S) == rank) & tmask_t
            owned = torch.cat([seq_owned, trk_owned])

            x_win = torch.empty((win_rows, D), dtype=torch.bfloat16, device=dev)
            _fill_rank_x(x_win, x_pad, S)
            a_win = a_pad[offset : offset + win_rows]
            p_win = p_pad[offset : offset + win_rows] if epi == 1 else None
            out_win = torch.full(
                (win_rows, D), float("nan"), dtype=torch.bfloat16, device=dev
            )
            ns_local = torch.full(
                (2 * B, HALO_ROWS, D), float("nan"), dtype=torch.bfloat16, device=dev
            )

            y_win = sp_fused_sconv(
                x_win,
                w,
                cache,
                ns_local,
                si=si_win,
                query_start_loc=qsl_win,
                cache_indices=meta_full["cache_indices"],
                has_initial_state=meta_full["has_initial_state"],
                owned=owned,
                valid_rows=S,
                ctx=ctx,
                attention=a_win,
                partial=p_win,
                track_rows=trows_win,
                track_mask=tmask_t,
                out=out_win,
            )
            ctx.check_error()

            write_mask = torch.cat([seq_owned, trk_owned & tmask_t])
            _check_rank_out(
                y_win, ref_y_full, ns_local, ref_ns_full, write_mask, S, T, case_name
            )
            ns_sum = torch.where(
                write_mask.view(-1, 1, 1), ns_local, torch.zeros_like(ns_local)
            )
            dist.all_reduce(ns_sum)
            err_ns = checkAllclose(
                ref_ns_full.float(), ns_sum.float(), rtol=0.0, atol=0.0
            )
            assert (
                err_ns == 0
            ), f"{case_name} rank {rank}: synced next_state err={err_ns}"
            dist.barrier(group=gloo)
            if rank == 0:
                aiter.logger.info("[PASS] dist %s", case_name)

        # 2. 10x back-to-back CUDAGraph replays with NO intervening all_reduce (2.5x HALO_SLOTS
        #    wrap stress test validating ack backpressure & last-post-CTA epoch advance!).
        S_cg = 512
        T_cg, win_cg, offset_cg, meta_cg, qsl_cg, si_cg, owned_cg = (
            _make_single_seq_win(S_cg)
        )
        x_cg = torch.empty((win_cg, D), dtype=torch.bfloat16, device=dev)
        a_cg = torch.randn((win_cg, D), dtype=torch.bfloat16, device=dev) * 0.3
        p_cg = torch.randn((win_cg, D), dtype=torch.bfloat16, device=dev) * 0.3
        w_cg = torch.randn((D, CONV_WIDTH), dtype=torch.bfloat16, device=dev) * 0.25
        dist.broadcast(w_cg, src=0)
        c_cg = torch.randn((16, HALO_ROWS, D), dtype=torch.bfloat16, device=dev) * 0.25
        dist.broadcast(c_cg, src=0)
        ns_cg = torch.full(
            (1, HALO_ROWS, D), float("nan"), dtype=torch.bfloat16, device=dev
        )
        out_cg = torch.full((win_cg, D), float("nan"), dtype=torch.bfloat16, device=dev)

        def _cg_body():
            sp_fused_sconv(
                x_cg,
                w_cg,
                c_cg,
                ns_cg,
                si=si_cg,
                query_start_loc=qsl_cg,
                cache_indices=meta_cg["cache_indices"],
                has_initial_state=meta_cg["has_initial_state"],
                owned=owned_cg,
                valid_rows=S_cg,
                ctx=ctx,
                attention=a_cg,
                partial=p_cg,
                out=out_cg,
            )

        s_cap = torch.cuda.Stream(device=dev)
        x_cg.zero_()
        s_cap.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s_cap):
            for _ in range(2):
                _cg_body()
        s_cap.synchronize()
        dist.barrier(group=gloo)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg, stream=s_cap):
            _cg_body()
        s_cap.synchronize()
        dist.barrier(group=gloo)

        # Replay 6 distinct payloads back-to-back on s_cap with no host sync between
        # replays (wrapping the 4-slot ring) + deliberate rank-0 skew to exercise ack
        # backpressure, retaining and checking every replay's output against FP32 oracle.
        n_wrap = 6
        x_steps, a_steps, p_steps, out_snaps, ns_snaps = [], [], [], [], []
        for k in range(n_wrap):
            g_k = torch.Generator(device=dev).manual_seed(9000 + k)
            x_steps.append(
                (torch.randn((T_cg, D), generator=g_k, device=dev) * 0.4).bfloat16()
            )
            a_steps.append(
                (torch.randn((T_cg, D), generator=g_k, device=dev) * 0.4).bfloat16()
            )
            p_steps.append(
                (torch.randn((T_cg, D), generator=g_k, device=dev) * 0.4).bfloat16()
            )
            out_snaps.append(torch.empty_like(out_cg))
            ns_snaps.append(torch.empty_like(ns_cg))
        skew_a = torch.randn((512, 512), dtype=torch.bfloat16, device=dev)
        skew_b = torch.randn((512, 512), dtype=torch.bfloat16, device=dev)
        s_cap.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s_cap):
            for k in range(n_wrap):
                if rank == 0:
                    _ = torch.matmul(skew_a, skew_b)
                _fill_rank_x(x_cg, x_steps[k], S_cg)
                out_cg.fill_(float("nan"))
                ns_cg.fill_(float("nan"))
                a_cg.copy_(a_steps[k][offset_cg : offset_cg + win_cg])
                p_cg.copy_(p_steps[k][offset_cg : offset_cg + win_cg])
                cg.replay()
                out_snaps[k].copy_(out_cg)
                ns_snaps[k].copy_(ns_cg)
        s_cap.synchronize()
        ctx.check_error()
        for k in range(n_wrap):
            ref_k, ref_ns_k = run_torch(
                x_steps[k],
                w_cg,
                c_cg,
                meta_cg["qsl"],
                meta_cg["cache_indices"],
                meta_cg["has_initial_state"],
                attention=a_steps[k],
                partial=p_steps[k],
            )
            _check_rank_out(
                out_snaps[k],
                ref_k,
                ns_snaps[k],
                ref_ns_k,
                owned_cg,
                S_cg,
                T_cg,
                f"CG wrap replay {k}",
            )
        del cg

        # Verify ctx.reset() + post-reset launch + 64-bit epoch rollover across 2^31.
        ctx.reset()
        assert int(ctx.epoch_buf[0].item()) == 1
        _fill_rank_x(x_cg, x_steps[0], S_cg)
        out_cg.fill_(float("nan"))
        ns_cg.fill_(float("nan"))
        a_cg.copy_(a_steps[0][offset_cg : offset_cg + win_cg])
        p_cg.copy_(p_steps[0][offset_cg : offset_cg + win_cg])
        _cg_body()
        ctx.check_error()
        assert int(ctx.epoch_buf[0].item()) == 2
        ref_0, ref_ns_0 = run_torch(
            x_steps[0],
            w_cg,
            c_cg,
            meta_cg["qsl"],
            meta_cg["cache_indices"],
            meta_cg["has_initial_state"],
            attention=a_steps[0],
            partial=p_steps[0],
        )
        _check_rank_out(
            out_cg, ref_0, ns_cg, ref_ns_0, owned_cg, S_cg, T_cg, "Post-reset"
        )

        # Rollover boundary test: cross 2^31 - 2 -> 2^31 - 1 -> 2^31 -> 2^31 + 1.
        # Seed ack_flags to roll_base - 1 to simulate prior completed epochs.
        ctx.reset()
        roll_base = (1 << 31) - 2
        ctx.ctrl_buf[0] = roll_base
        import ctypes

        from aiter.ops.flydsl.ipc_heap import IpcHeap
        from aiter.ops.flydsl.kernels.sp_short_conv import ACK_FLAG_BASE

        seed_acks = torch.full((8,), roll_base - 1, dtype=torch.int64, device=dev)
        hip = IpcHeap._load_hip()
        IpcHeap._hip_check(
            hip.hipMemcpy(
                ctypes.c_void_p(ctx.ipc_me_va + ACK_FLAG_BASE),
                ctypes.c_void_p(int(seed_acks.data_ptr())),
                ctypes.c_size_t(64),
                3,  # hipMemcpyDeviceToDevice
            ),
            what="hipMemcpy(seed_ack_flags)",
        )
        torch.cuda.synchronize(dev)
        dist.barrier(group=gloo)
        for k in range(4):
            _fill_rank_x(x_cg, x_steps[k], S_cg)
            out_cg.fill_(float("nan"))
            ns_cg.fill_(float("nan"))
            a_cg.copy_(a_steps[k][offset_cg : offset_cg + win_cg])
            p_cg.copy_(p_steps[k][offset_cg : offset_cg + win_cg])
            _cg_body()
        ctx.check_error()
        assert int(ctx.epoch_buf[0].item()) == roll_base + 4
        ref_last, ref_ns_last = run_torch(
            x_steps[3],
            w_cg,
            c_cg,
            meta_cg["qsl"],
            meta_cg["cache_indices"],
            meta_cg["has_initial_state"],
            attention=a_steps[3],
            partial=p_steps[3],
        )
        _check_rank_out(
            out_cg,
            ref_last,
            ns_cg,
            ref_ns_last,
            owned_cg,
            S_cg,
            T_cg,
            "Epoch 2^31 rollover",
        )
        dist.barrier(group=gloo)
        if rank == 0:
            aiter.logger.info(
                "[PASS] dist 6x distinct CUDAGraph HALO_SLOTS wrap + ctx.reset() + 2^31 rollover"
            )

        # 3. When world > 2, verify large D > 6144 (n_batch > 8) sequential rank-1 push.
        if world > 2:
            D_lg, S_lg = 6656, 16
            T_lg, win_lg, offset_lg, meta_lg, qsl_lg, si_lg, own_lg = (
                _make_single_seq_win(S_lg)
            )
            ctx_lg = SpHaloContext(dist.group.WORLD, model_dim=D_lg, device=dev)
            try:
                g_lg = torch.Generator(device=dev).manual_seed(777)
                x_lg = (
                    torch.randn((T_lg, D_lg), generator=g_lg, device=dev) * 0.4
                ).bfloat16()
                a_lg = (
                    torch.randn((T_lg, D_lg), generator=g_lg, device=dev) * 0.4
                ).bfloat16()
                w_lg = (
                    torch.randn((D_lg, CONV_WIDTH), generator=g_lg, device=dev) * 0.25
                ).bfloat16()
                c_lg = (
                    torch.randn((8, HALO_ROWS, D_lg), generator=g_lg, device=dev) * 0.25
                ).bfloat16()
                x_win_lg = torch.empty((win_lg, D_lg), dtype=torch.bfloat16, device=dev)
                _fill_rank_x(x_win_lg, x_lg, S_lg)
                out_lg = torch.full(
                    (win_lg, D_lg), float("nan"), dtype=torch.bfloat16, device=dev
                )
                ns_lg = torch.full(
                    (1, HALO_ROWS, D_lg), float("nan"), dtype=torch.bfloat16, device=dev
                )
                sp_fused_sconv(
                    x_win_lg,
                    w_lg,
                    c_lg,
                    ns_lg,
                    si=si_lg,
                    query_start_loc=qsl_lg,
                    cache_indices=meta_lg["cache_indices"],
                    has_initial_state=meta_lg["has_initial_state"],
                    owned=own_lg,
                    valid_rows=S_lg,
                    ctx=ctx_lg,
                    attention=a_lg[offset_lg : offset_lg + win_lg],
                    out=out_lg,
                )
                ctx_lg.check_error()
                ref_lg, ref_ns_lg = run_torch(
                    x_lg,
                    w_lg,
                    c_lg,
                    meta_lg["qsl"],
                    meta_lg["cache_indices"],
                    meta_lg["has_initial_state"],
                    attention=a_lg,
                )
                _check_rank_out(
                    out_lg, ref_lg, ns_lg, ref_ns_lg, own_lg, S_lg, T_lg, f"D={D_lg}"
                )
                dist.barrier(group=gloo)
                if rank == 0:
                    aiter.logger.info(
                        "[PASS] dist D=%d (n_batch>8) sequential push", D_lg
                    )
            finally:
                ctx_lg.close()
    finally:
        ctx.close()
        dist.destroy_process_group()


def main() -> None:
    try:
        import flydsl  # noqa: F401
    except ImportError:
        aiter.logger.warning("FlyDSL is not available; skipping sp_short_conv test")
        return

    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "sp_short_conv unsupported on %s; skipping", get_gfx_runtime()
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="Test standalone FlyDSL fused SP short convolution",
    )
    parser.add_argument(
        "-s", "--rows", type=int, nargs="*", default=[512, 2048, 4096, 8192]
    )
    parser.add_argument("-d", "--dim", type=int, nargs="*", default=[4608])
    parser.add_argument("--epilogue", type=int, nargs="*", default=[1, 2])
    parser.add_argument("--track", type=str, nargs="*", default=["inert", "active"])
    args = parser.parse_args()

    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        _run_dist_sp_verification()
        return

    device = torch.device("cuda", torch.cuda.current_device())
    _verify_edge_cases(device)

    df = []
    for dim, epilogue, track, rows in itertools.product(
        args.dim, args.epilogue, args.track, args.rows
    ):
        df.append(test_sp_short_conv(rows, dim, epilogue, track))
    df = pd.DataFrame(df)
    aiter.logger.info(
        "flydsl sp_short_conv summary (markdown):\n%s", df.to_markdown(index=False)
    )


if __name__ == "__main__":
    main()
