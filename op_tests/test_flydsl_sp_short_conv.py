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
    B = len(seq_lens)
    offsets = [0]
    for ln in seq_lens:
        offsets.append(offsets[-1] + ln)
    qsl = torch.tensor(offsets, dtype=torch.int32, device=device)
    cu = qsl.to(torch.int64)
    si_list = []
    for bi, ln in enumerate(seq_lens):
        si_list.extend([bi] * ln)
    si = torch.tensor(si_list, dtype=torch.int32, device=device)
    cache_indices = torch.tensor(slots, dtype=ci_dtype, device=device)
    has_initial_state = torch.tensor(has_init, dtype=torch.bool, device=device)
    safe_idx = cache_indices.clamp(min=0).to(torch.int64)
    cache_mask = (has_initial_state & (cache_indices > 0)).view(B, 1, 1)
    return {
        "qsl": qsl,
        "cu": cu,
        "si": si,
        "cache_indices": cache_indices,
        "has_initial_state": has_initial_state,
        "safe_idx": safe_idx,
        "cache_mask": cache_mask,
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

    from aiter.ops.flydsl import (
        SpHaloContext,
        close_all_sp_halo_contexts,
        get_or_create_sp_halo_ctx,
        sp_fused_sconv,
    )
    from aiter.ops.flydsl import sp_short_conv as _sp_mod
    from aiter.ops.flydsl.kernels.sp_short_conv import select_grid_x

    assert SpHaloContext is _sp_mod.SpHaloContext
    assert close_all_sp_halo_contexts is _sp_mod.close_all_sp_halo_contexts
    assert get_or_create_sp_halo_ctx is _sp_mod.get_or_create_sp_halo_ctx
    assert sp_fused_sconv is _sp_mod.sp_fused_sconv

    # select_grid_x invariants.
    old_grid_env = os.environ.get("AITER_SP_SCONV_GRID")
    try:
        os.environ["AITER_SP_SCONV_GRID"] = "1"
        assert select_grid_x(512, 9728, 256, world=4) >= 20
        os.environ.pop("AITER_SP_SCONV_GRID", None)
        assert select_grid_x(512, 4608, 512, world=1) >= 18
    finally:
        if old_grid_env is None:
            os.environ.pop("AITER_SP_SCONV_GRID", None)
        else:
            os.environ["AITER_SP_SCONV_GRID"] = old_grid_env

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

    # Signed -0.0 preservation check on channel 1000.
    attn[:, 1000] = -0.0
    part_bf16[:, 1000] = -0.0
    part_fp32[:, 1000] = -0.0
    w_bf16[1000] = 0.0
    x[:, 1000] = -0.0
    cache[:, :, 1000] = -0.0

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
    ]

    # Strided non-contiguous sconv_cache check.
    pool = (
        torch.randn((32, 4, HALO_ROWS, D), generator=g, device=device) * 0.3
    ).bfloat16()
    strided_cache = pool[:, 2]
    assert not strided_cache.is_contiguous()
    assert strided_cache.stride(0) == 4 * HALO_ROWS * D
    cases.append(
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
        )
    )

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
        out_dt = (
            p_arg.dtype if (a_arg is not None and p_arg is not None) else torch.bfloat16
        )
        out_buf = torch.full((T, D), float("nan"), dtype=out_dt, device=device)
        ns = torch.full(
            (len(own), HALO_ROWS, D), float("nan"), dtype=torch.bfloat16, device=device
        )
        cache_before = cache_arg.clone()
        got_y = sp_fused_sconv(
            x,
            w_arg,
            cache_arg,
            ns,
            safe_idx=m["safe_idx"],
            cache_mask=m["cache_mask"],
            cu=m["cu"],
            si=m["si"],
            query_start_loc=m["qsl"],
            cache_indices=m["cache_indices"],
            has_initial_state=m["has_initial_state"],
            owned=own,
            valid_rows=T,
            attention=a_arg,
            partial=p_arg,
            track_rows=tr_arg,
            track_mask=tm_arg,
            use_residual=use_res,
            out=out_buf,
        )
        torch.cuda.synchronize(device)
        # sconv_cache must be strictly immutable during conv.
        assert torch.equal(cache_arg, cache_before), f"{label}: sconv_cache mutated!"
        assert not torch.isnan(got_y).any(), f"{label}: NaN in output"
        ref_y, ref_ns = run_torch(
            x,
            w_arg,
            cache_arg,
            m["qsl"],
            m["cache_indices"],
            m["has_initial_state"],
            attention=a_arg,
            partial=p_arg,
            track_rows=tr_arg,
            track_mask=tm_arg,
            owned=own,
            use_residual=use_res,
        )
        err_y = checkAllclose(
            ref_y.to(dtypes.fp32),
            got_y.to(dtypes.fp32),
            rtol=1e-2,
            atol=1e-2,
            msg=f"{label} output",
        )
        assert err_y == 0, f"{label}: output mismatch {err_y:.4%}"
        _assert_next_state(ns, ref_ns, own, tr_arg, tm_arg, label)
        if a_arg is not None and p_arg is None and use_res:
            # Verify -0.0 signbit preserved on channel 1000.
            assert torch.equal(
                got_y[:, 1000].view(torch.uint16), ref_y[:, 1000].view(torch.uint16)
            ), f"{label}: -0.0 signbit lost"

    # Dedicated negative cache_indices < -1 (ci=-2) with his=True & qlen=1 check.
    m_neg = _build_metadata([1, 2], [True, True], [-2, 3], device)
    x_neg = (torch.randn((3, D), generator=g, device=device) * 0.4).bfloat16()
    ns_neg = torch.full(
        (2, HALO_ROWS, D), float("nan"), dtype=torch.bfloat16, device=device
    )
    out_neg = torch.full((3, D), float("nan"), dtype=torch.bfloat16, device=device)
    own_neg = torch.ones(2, dtype=torch.bool, device=device)
    got_neg = sp_fused_sconv(
        x_neg,
        w_bf16,
        cache,
        ns_neg,
        safe_idx=m_neg["safe_idx"],
        cache_mask=m_neg["cache_mask"],
        cu=m_neg["cu"],
        si=m_neg["si"],
        query_start_loc=m_neg["qsl"],
        cache_indices=m_neg["cache_indices"],
        has_initial_state=m_neg["has_initial_state"],
        owned=own_neg,
        valid_rows=3,
        out=out_neg,
    )
    torch.cuda.synchronize(device)
    ref_y_neg, ref_ns_neg = run_torch(
        x_neg,
        w_bf16,
        cache,
        m_neg["qsl"],
        m_neg["cache_indices"],
        m_neg["has_initial_state"],
        owned=own_neg,
    )
    assert (
        checkAllclose(
            ref_y_neg.to(dtypes.fp32), got_neg.to(dtypes.fp32), rtol=1e-2, atol=1e-2
        )
        == 0
    )
    _assert_next_state(ns_neg, ref_ns_neg, own_neg, None, None, "neg_ci_lt_minus1")

    # Non-multiple-of-512 model_dim (D=520) with epilogue=1, partial_fp32=False/True, weight_fp32=True, has_track=True.
    D_odd = 520
    seq_odd = [0, 1, 3, 25, 2]
    his_odd = [False, True, False, True, True]
    slots_odd = [0, 2, -2, 4, PAD_SLOT_ID]
    T_odd = sum(seq_odd)
    B_odd = len(seq_odd)
    m_odd = _build_metadata(seq_odd, his_odd, slots_odd, device)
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
        out_odd = torch.full(
            (T_odd, D_odd), float("nan"), dtype=p_odd.dtype, device=device
        )
        ns_odd = torch.full(
            (2 * B_odd, HALO_ROWS, D_odd),
            float("nan"),
            dtype=torch.bfloat16,
            device=device,
        )
        c_odd_before = c_odd.clone()
        got_odd = sp_fused_sconv(
            x_odd,
            w_odd_fp32,
            c_odd,
            ns_odd,
            safe_idx=m_odd["safe_idx"],
            cache_mask=m_odd["cache_mask"],
            cu=m_odd["cu"],
            si=m_odd["si"],
            query_start_loc=m_odd["qsl"],
            cache_indices=m_odd["cache_indices"],
            has_initial_state=m_odd["has_initial_state"],
            owned=own_odd,
            valid_rows=T_odd,
            attention=a_odd,
            partial=p_odd,
            track_rows=tr_odd,
            track_mask=tm_odd,
            out=out_odd,
        )
        torch.cuda.synchronize(device)
        assert torch.equal(c_odd, c_odd_before), f"{p_label}: sconv_cache mutated!"
        assert not torch.isnan(got_odd).any(), f"{p_label}: NaN in output"
        ref_y_odd, ref_ns_odd = run_torch(
            x_odd,
            w_odd_fp32,
            c_odd,
            m_odd["qsl"],
            m_odd["cache_indices"],
            m_odd["has_initial_state"],
            attention=a_odd,
            partial=p_odd,
            track_rows=tr_odd,
            track_mask=tm_odd,
            owned=own_odd,
        )
        assert (
            checkAllclose(
                ref_y_odd.to(dtypes.fp32), got_odd.to(dtypes.fp32), rtol=1e-2, atol=1e-2
            )
            == 0
        ), f"{p_label}: output mismatch"
        _assert_next_state(ns_odd, ref_ns_odd, own_odd, tr_odd, tm_odd, p_label)

    # Large 4096-row resumed sequence immutability & out=None check.
    m_big = _build_metadata([4096], [True], [5], device)
    x_big = (torch.randn((4096, D), generator=g, device=device) * 0.4).bfloat16()
    a_big = (torch.randn((4096, D), generator=g, device=device) * 0.4).bfloat16()
    p_big = (torch.randn((4096, D), generator=g, device=device) * 0.4).bfloat16()
    ns_big = torch.full(
        (1, HALO_ROWS, D), float("nan"), dtype=torch.bfloat16, device=device
    )
    own_big = torch.ones(1, dtype=torch.bool, device=device)
    c_snap = cache.clone()
    y_big = sp_fused_sconv(
        x_big,
        w_bf16,
        cache,
        ns_big,
        safe_idx=m_big["safe_idx"],
        cache_mask=m_big["cache_mask"],
        cu=m_big["cu"],
        si=m_big["si"],
        query_start_loc=m_big["qsl"],
        cache_indices=m_big["cache_indices"],
        has_initial_state=m_big["has_initial_state"],
        owned=own_big,
        valid_rows=4096,
        attention=a_big,
        partial=p_big,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(cache, c_snap), "4096-row resumed seq mutated sconv_cache!"
    ref_y_big, ref_ns_big = run_torch(
        x_big,
        w_bf16,
        cache,
        m_big["qsl"],
        m_big["cache_indices"],
        m_big["has_initial_state"],
        attention=a_big,
        partial=p_big,
        owned=own_big,
    )
    assert not torch.isnan(y_big).any(), "4096-row output contains NaN"
    assert (
        checkAllclose(
            ref_y_big.to(dtypes.fp32), y_big.to(dtypes.fp32), rtol=1e-2, atol=1e-2
        )
        == 0
    ), "4096-row output mismatch"
    _assert_next_state(ns_big, ref_ns_big, own_big, None, None, "4096_big")

    # FakeTensorMode tracing check.
    with FakeTensorMode():
        fx_x = torch.empty((16, D), dtype=torch.bfloat16, device=device)
        fx_w = torch.empty((D, CONV_WIDTH), dtype=torch.bfloat16, device=device)
        fx_c = torch.empty((4, HALO_ROWS, D), dtype=torch.bfloat16, device=device)
        fx_ns = torch.empty((1, HALO_ROWS, D), dtype=torch.bfloat16, device=device)
        fx_safe = torch.empty((1,), dtype=torch.int64, device=device)
        fx_cm = torch.empty((1, 1, 1), dtype=torch.bool, device=device)
        fx_cu = torch.empty((2,), dtype=torch.int64, device=device)
        fx_si = torch.empty((16,), dtype=torch.int32, device=device)
        fx_qsl = torch.empty((2,), dtype=torch.int32, device=device)
        fx_ci = torch.empty((1,), dtype=torch.int32, device=device)
        fx_his = torch.empty((1,), dtype=torch.bool, device=device)
        fx_own = torch.empty((1,), dtype=torch.bool, device=device)
        fx_y = sp_fused_sconv(
            fx_x,
            fx_w,
            fx_c,
            fx_ns,
            safe_idx=fx_safe,
            cache_mask=fx_cm,
            cu=fx_cu,
            si=fx_si,
            query_start_loc=fx_qsl,
            cache_indices=fx_ci,
            has_initial_state=fx_his,
            owned=fx_own,
            valid_rows=16,
        )
        assert isinstance(fx_y, FakeTensor)
        assert fx_y.shape == (16, D) and fx_y.dtype == torch.bfloat16

    # Focused host-validation checks.
    m0 = _build_metadata(seq_lens, has_init, slots, device)
    ns_val = torch.empty((B, HALO_ROWS, D), dtype=torch.bfloat16, device=device)
    own_val = torch.ones(B, dtype=torch.bool, device=device)
    base_kw = {
        "safe_idx": m0["safe_idx"],
        "cache_mask": m0["cache_mask"],
        "cu": m0["cu"],
        "si": m0["si"],
        "query_start_loc": m0["qsl"],
        "cache_indices": m0["cache_indices"],
        "has_initial_state": m0["has_initial_state"],
        "owned": own_val,
        "valid_rows": T,
    }
    _expect_value_error(
        lambda: sp_fused_sconv(
            x, w_bf16, cache, ns_val, **{**base_kw, "si": m0["si"].long()}
        ),
        "si wrong dtype",
    )
    _expect_value_error(
        lambda: sp_fused_sconv(
            x, w_bf16, cache, ns_val, **{**base_kw, "cu": m0["cu"].int()}
        ),
        "cu wrong dtype",
    )
    _expect_value_error(
        lambda: sp_fused_sconv(
            x,
            w_bf16,
            cache,
            ns_val,
            **{**base_kw, "cache_indices": m0["cache_indices"].to(torch.int16)},
        ),
        "cache_indices wrong dtype",
    )
    _expect_value_error(
        lambda: sp_fused_sconv(
            x,
            w_bf16,
            cache,
            torch.empty((2 * B, HALO_ROWS, D), dtype=torch.bfloat16, device=device),
            **base_kw,
            track_rows=trows,
            track_mask=tmask_active,
        ),
        "owned len B with track_rows",
    )
    w_nc = w_bf16.t().contiguous().t()
    _expect_value_error(
        lambda: sp_fused_sconv(x, w_nc, cache, ns_val, **base_kw),
        "non-contiguous weight_2d",
    )
    attn_nc = torch.empty((D, T), dtype=torch.bfloat16, device=device).t()
    _expect_value_error(
        lambda: sp_fused_sconv(x, w_bf16, cache, ns_val, **base_kw, attention=attn_nc),
        "non-contiguous attention",
    )
    si_nc = torch.zeros(2 * T, dtype=torch.int32, device=device)[::2]
    _expect_value_error(
        lambda: sp_fused_sconv(x, w_bf16, cache, ns_val, **{**base_kw, "si": si_nc}),
        "non-contiguous si",
    )
    _expect_value_error(
        lambda: sp_fused_sconv(x, w_bf16, cache, ns_val, **base_kw, out=x),
        "out aliases x_win",
    )
    _expect_value_error(
        lambda: sp_fused_sconv(x, w_bf16, cache, cache[:B], **base_kw),
        "next_state overlaps sconv_cache",
    )
    bad_c1 = torch.as_strided(cache, (2, HALO_ROWS, D), (HALO_ROWS * D, D // 2, 1))
    _expect_value_error(
        lambda: sp_fused_sconv(x, w_bf16, bad_c1, ns_val, **base_kw),
        "sconv_cache stride(1) < D",
    )
    bad_c_align = torch.as_strided(
        cache,
        (2, HALO_ROWS, D),
        (HALO_ROWS * (D + 4), D + 4, 1),
    )
    _expect_value_error(
        lambda: sp_fused_sconv(x, w_bf16, bad_c_align, ns_val, **base_kw),
        "sconv_cache unaligned stride(1)",
    )
    _expect_value_error(
        lambda: sp_fused_sconv(
            x, w_bf16, cache, ns_val, **{**base_kw, "valid_rows": 0}
        ),
        "world=1 valid_rows=0",
    )
    _expect_value_error(
        lambda: sp_fused_sconv(
            x, w_bf16, cache, ns_val, **{**base_kw, "valid_rows": T - 1}
        ),
        "world=1 valid_rows=T-1",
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
            safe_idx=meta["safe_idx"],
            cache_mask=meta["cache_mask"],
            cu=meta["cu"],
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
            cu_win = (meta_full["cu"] - offset).clamp(0, win_rows)
            qsl_win = (meta_full["qsl"] - offset).clamp(0, win_rows).to(torch.int32)
            si_win = si_pad[offset : offset + win_rows]
            trows_win = (trows_t - offset).clamp(0, win_rows - 1)

            qsl_l = meta_full["qsl"].long()
            slens = qsl_l[1:] - qsl_l[:-1]
            seq_owned = (((qsl_l[1:] - 1) // S) == rank) & (slens > 0)
            trk_owned = ((trows_t[:, -1] // S) == rank) & tmask_t
            owned = torch.cat([seq_owned, trk_owned])

            # Fill incoming halo slots with NaN to prove IPC halo exchange populated them!
            x_win = torch.full(
                (win_rows, D), float("nan"), dtype=torch.bfloat16, device=dev
            )
            own_blk = x_pad[rank * S : (rank + 1) * S]
            if rank == 0:
                x_win[:S].copy_(own_blk)
            else:
                x_win[HALO_ROWS : HALO_ROWS + S].copy_(own_blk)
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
                safe_idx=meta_full["safe_idx"],
                cache_mask=meta_full["cache_mask"],
                cu=cu_win,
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

            # Check owned live block rows against full-row FP32 oracle.
            assert not torch.isnan(y_win).any(), f"{case_name} rank {rank}: NaN in out"
            blk_start = 0 if rank == 0 else HALO_ROWS
            lo, hi = rank * S, min((rank + 1) * S, T)
            got_blk = y_win[blk_start : blk_start + (hi - lo)]
            err_blk = checkAllclose(
                ref_y_full[lo:hi].float(), got_blk.float(), rtol=1e-2, atol=1e-2
            )
            assert err_blk == 0, f"{case_name} rank {rank}: block err={err_blk}"

            # Verify untouched slots remain NaN, then mask and reduce across ranks.
            write_mask = torch.cat([seq_owned, trk_owned & tmask_t])
            if (~write_mask).any():
                assert torch.isnan(
                    ns_local[~write_mask]
                ).all(), f"{case_name} rank {rank}: untouched next_state overwritten"
            if write_mask.any():
                assert not torch.isnan(
                    ns_local[write_mask]
                ).any(), f"{case_name} rank {rank}: NaN in written next_state"
                err_loc = checkAllclose(
                    ref_ns_full[write_mask].float(),
                    ns_local[write_mask].float(),
                    rtol=0.0,
                    atol=0.0,
                )
                assert (
                    err_loc == 0
                ), f"{case_name} rank {rank}: local next_state err={err_loc}"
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
        T_cg = S_cg * world
        win_cg = S_cg + HALO_ROWS
        offset_cg = 0 if rank == 0 else rank * S_cg - HALO_ROWS
        meta_cg = _build_metadata([T_cg], [True], [3], dev)
        cu_cg = (meta_cg["cu"] - offset_cg).clamp(0, win_cg)
        qsl_cg = (meta_cg["qsl"] - offset_cg).clamp(0, win_cg).to(torch.int32)
        si_cg = meta_cg["si"][offset_cg : offset_cg + win_cg]
        owned_cg = torch.tensor([rank == world - 1], dtype=torch.bool, device=dev)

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
                safe_idx=meta_cg["safe_idx"],
                cache_mask=meta_cg["cache_mask"],
                cu=cu_cg,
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

        # Replay 10 times back-to-back on the stream without host sync between replays,
        # then check final mutated replay against FP32 oracle.
        with torch.cuda.stream(s_cap):
            for _ in range(9):
                cg.replay()
        s_cap.synchronize()
        dist.barrier(group=gloo)

        g_fin = torch.Generator(device=dev).manual_seed(9999)
        x_fin = (torch.randn((T_cg, D), generator=g_fin, device=dev) * 0.4).bfloat16()
        a_fin = (torch.randn((T_cg, D), generator=g_fin, device=dev) * 0.4).bfloat16()
        p_fin = (torch.randn((T_cg, D), generator=g_fin, device=dev) * 0.4).bfloat16()
        x_cg.fill_(float("nan"))
        out_cg.fill_(float("nan"))
        ns_cg.fill_(float("nan"))
        if rank == 0:
            x_cg[:S_cg].copy_(x_fin[:S_cg])
        else:
            x_cg[HALO_ROWS : HALO_ROWS + S_cg].copy_(
                x_fin[rank * S_cg : (rank + 1) * S_cg]
            )
        a_cg.copy_(a_fin[offset_cg : offset_cg + win_cg])
        p_cg.copy_(p_fin[offset_cg : offset_cg + win_cg])
        with torch.cuda.stream(s_cap):
            cg.replay()
        s_cap.synchronize()
        ctx.check_error()
        del cg

        ref_fin, ref_ns_fin = run_torch(
            x_fin,
            w_cg,
            c_cg,
            meta_cg["qsl"],
            meta_cg["cache_indices"],
            meta_cg["has_initial_state"],
            attention=a_fin,
            partial=p_fin,
        )
        blk_s = 0 if rank == 0 else HALO_ROWS
        assert not torch.isnan(out_cg).any(), f"CG wrap replay rank {rank}: NaN in out"
        err_fin = checkAllclose(
            ref_fin[rank * S_cg : (rank + 1) * S_cg].float(),
            out_cg[blk_s : blk_s + S_cg].float(),
            rtol=1e-2,
            atol=1e-2,
        )
        assert err_fin == 0, f"CG wrap replay rank {rank}: err={err_fin}"
        if bool(owned_cg[0].item()):
            assert not torch.isnan(ns_cg).any(), f"CG wrap rank {rank}: NaN in ns_cg"
            err_ns_cg = checkAllclose(
                ref_ns_fin.float(), ns_cg.float(), rtol=0.0, atol=0.0
            )
            assert err_ns_cg == 0, f"CG wrap rank {rank}: ns_cg err={err_ns_cg}"
        else:
            assert torch.isnan(
                ns_cg
            ).all(), f"CG wrap rank {rank}: non-owner wrote ns_cg"

        # 3. Verify ctx.reset() + one post-reset launch.
        ctx.reset()
        assert int(ctx.epoch_buf[0].item()) == 1
        g_rst = torch.Generator(device=dev).manual_seed(12345)
        x_rst_full = (
            torch.randn((T_cg, D), generator=g_rst, device=dev) * 0.4
        ).bfloat16()
        a_rst_full = (
            torch.randn((T_cg, D), generator=g_rst, device=dev) * 0.4
        ).bfloat16()
        p_rst_full = (
            torch.randn((T_cg, D), generator=g_rst, device=dev) * 0.4
        ).bfloat16()
        x_cg.fill_(float("nan"))
        out_cg.fill_(float("nan"))
        ns_cg.fill_(float("nan"))
        if rank == 0:
            x_cg[:S_cg].copy_(x_rst_full[:S_cg])
        else:
            x_cg[HALO_ROWS : HALO_ROWS + S_cg].copy_(
                x_rst_full[rank * S_cg : (rank + 1) * S_cg]
            )
        a_cg.copy_(a_rst_full[offset_cg : offset_cg + win_cg])
        p_cg.copy_(p_rst_full[offset_cg : offset_cg + win_cg])
        sp_fused_sconv(
            x_cg,
            w_cg,
            c_cg,
            ns_cg,
            safe_idx=meta_cg["safe_idx"],
            cache_mask=meta_cg["cache_mask"],
            cu=cu_cg,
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
        ctx.check_error()
        assert int(ctx.epoch_buf[0].item()) == 2
        ref_rst, ref_ns_rst = run_torch(
            x_rst_full,
            w_cg,
            c_cg,
            meta_cg["qsl"],
            meta_cg["cache_indices"],
            meta_cg["has_initial_state"],
            attention=a_rst_full,
            partial=p_rst_full,
        )
        assert not torch.isnan(out_cg).any(), f"Post-reset rank {rank}: NaN in out"
        err_rst = checkAllclose(
            ref_rst[rank * S_cg : (rank + 1) * S_cg].float(),
            out_cg[blk_s : blk_s + S_cg].float(),
            rtol=1e-2,
            atol=1e-2,
        )
        assert err_rst == 0, f"Post-reset rank {rank}: err={err_rst}"
        if bool(owned_cg[0].item()):
            assert not torch.isnan(ns_cg).any(), f"Post-reset rank {rank}: NaN in ns"
            assert (
                checkAllclose(ref_ns_rst.float(), ns_cg.float(), rtol=0.0, atol=0.0)
                == 0
            )
        else:
            assert torch.isnan(
                ns_cg
            ).all(), f"Post-reset rank {rank}: non-owner wrote ns"
        dist.barrier(group=gloo)
        if rank == 0:
            aiter.logger.info(
                "[PASS] dist 10x back-to-back CUDAGraph HALO_SLOTS wrap + ctx.reset()"
            )

        # 4. When world > 2, verify large D > 6144 (n_batch > 8) sequential rank-1 push.
        if world > 2:
            D_lg = 6656
            S_lg = 16
            T_lg = S_lg * world
            win_lg = S_lg + HALO_ROWS
            offset_lg = 0 if rank == 0 else rank * S_lg - HALO_ROWS
            ctx_lg = SpHaloContext(dist.group.WORLD, model_dim=D_lg, device=dev)
            try:
                g_lg = torch.Generator(device=dev).manual_seed(777)
                x_lg_full = (
                    torch.randn((T_lg, D_lg), generator=g_lg, device=dev) * 0.4
                ).bfloat16()
                a_lg_full = (
                    torch.randn((T_lg, D_lg), generator=g_lg, device=dev) * 0.4
                ).bfloat16()
                w_lg = (
                    torch.randn((D_lg, CONV_WIDTH), generator=g_lg, device=dev) * 0.25
                ).bfloat16()
                c_lg = (
                    torch.randn((8, HALO_ROWS, D_lg), generator=g_lg, device=dev) * 0.25
                ).bfloat16()
                meta_lg = _build_metadata([T_lg], [True], [3], dev)
                cu_lg = (meta_lg["cu"] - offset_lg).clamp(0, win_lg)
                qsl_lg = (meta_lg["qsl"] - offset_lg).clamp(0, win_lg).to(torch.int32)
                si_lg = meta_lg["si"][offset_lg : offset_lg + win_lg]
                own_lg = torch.tensor([rank == world - 1], dtype=torch.bool, device=dev)

                x_win_lg = torch.full(
                    (win_lg, D_lg), float("nan"), dtype=torch.bfloat16, device=dev
                )
                if rank == 0:
                    x_win_lg[:S_lg].copy_(x_lg_full[:S_lg])
                else:
                    x_win_lg[HALO_ROWS : HALO_ROWS + S_lg].copy_(
                        x_lg_full[rank * S_lg : (rank + 1) * S_lg]
                    )
                a_win_lg = a_lg_full[offset_lg : offset_lg + win_lg]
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
                    safe_idx=meta_lg["safe_idx"],
                    cache_mask=meta_lg["cache_mask"],
                    cu=cu_lg,
                    si=si_lg,
                    query_start_loc=qsl_lg,
                    cache_indices=meta_lg["cache_indices"],
                    has_initial_state=meta_lg["has_initial_state"],
                    owned=own_lg,
                    valid_rows=S_lg,
                    ctx=ctx_lg,
                    attention=a_win_lg,
                    out=out_lg,
                )
                ctx_lg.check_error()
                ref_lg, ref_ns_lg = run_torch(
                    x_lg_full,
                    w_lg,
                    c_lg,
                    meta_lg["qsl"],
                    meta_lg["cache_indices"],
                    meta_lg["has_initial_state"],
                    attention=a_lg_full,
                )
                blk_lg = 0 if rank == 0 else HALO_ROWS
                assert not torch.isnan(out_lg).any()
                assert (
                    checkAllclose(
                        ref_lg[rank * S_lg : (rank + 1) * S_lg].float(),
                        out_lg[blk_lg : blk_lg + S_lg].float(),
                        rtol=1e-2,
                        atol=1e-2,
                    )
                    == 0
                )
                if bool(own_lg[0].item()):
                    assert (
                        checkAllclose(
                            ref_ns_lg.float(), ns_lg.float(), rtol=0.0, atol=0.0
                        )
                        == 0
                    )
                else:
                    assert torch.isnan(ns_lg).all()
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
