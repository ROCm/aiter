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
        if is_own and slot != PAD_SLOT_ID and qlen > 0:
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


def _verify_edge_cases(device: torch.device) -> None:
    """Deterministic + random edge-case checks on 1 GPU (world=1, zero-IPC)."""
    from aiter.ops.flydsl.sp_short_conv import sp_fused_sconv

    D = 4608
    # Sequence lengths 0, 1, 2, 3, 4 + long resumed sequence, slot=-1, reserved slot=0.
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
    slots = [0, 2, 3, 4, 5, 6, 7, 8, 9, 0, 10, PAD_SLOT_ID]
    T = sum(seq_lens)
    B = len(seq_lens)

    g = torch.Generator(device=device).manual_seed(17)
    # Mix structured ramps and random values to expose indexing & tap-order mistakes.
    ramp = (
        torch.arange(T, device=device, dtype=torch.float32)[:, None] * 0.013
        + torch.arange(D, device=device, dtype=torch.float32)[None, :] * 0.0007
    )
    x = (
        (torch.sin(ramp) * 0.5 + torch.randn((T, D), generator=g, device=device) * 0.2)
        .bfloat16()
        .contiguous()
    )
    attn = (
        (torch.randn((T, D), generator=g, device=device) * 0.4).bfloat16().contiguous()
    )
    part_bf16 = (
        (torch.randn((T, D), generator=g, device=device) * 0.4).bfloat16().contiguous()
    )
    part_fp32 = (torch.randn((T, D), generator=g, device=device) * 0.4).contiguous()
    w_bf16 = (
        (torch.randn((D, CONV_WIDTH), generator=g, device=device) * 0.3)
        .bfloat16()
        .contiguous()
    )
    w_fp32 = (
        torch.randn((D, CONV_WIDTH), generator=g, device=device) * 0.3
    ).contiguous()
    cache = (
        (torch.randn((32, HALO_ROWS, D), generator=g, device=device) * 0.3)
        .bfloat16()
        .contiguous()
    )

    # Signed -0.0 preservation check on channel 1000.
    attn[:, 1000] = -0.0
    part_bf16[:, 1000] = -0.0
    part_fp32[:, 1000] = -0.0
    w_bf16[1000] = 0.0
    x[:, 1000] = -0.0
    cache[:, :, 1000] = -0.0

    trows = torch.zeros((B, HALO_ROWS), dtype=torch.int64, device=device)
    trows[8] = torch.tensor([100, 101, 102], dtype=torch.int64, device=device)
    tmask_active = torch.zeros(B, dtype=torch.bool, device=device)
    tmask_active[8] = True
    tmask_inert = torch.zeros(B, dtype=torch.bool, device=device)
    owned_2b = torch.ones(2 * B, dtype=torch.bool, device=device)

    cases = [
        ("epilogue0_plain_fp32w", None, None, w_fp32, None, None, torch.int32),
        (
            "epilogue1_bf16_active_track",
            attn,
            part_bf16,
            w_bf16,
            trows,
            tmask_active,
            torch.int32,
        ),
        (
            "epilogue1_fp32_ci64",
            attn,
            part_fp32,
            w_bf16,
            trows,
            tmask_active,
            torch.int64,
        ),
        (
            "epilogue2_boundary_inert_track",
            attn,
            None,
            w_bf16,
            trows,
            tmask_inert,
            torch.int32,
        ),
    ]
    for label, a_arg, p_arg, w_arg, tr_arg, tm_arg, ci_dt in cases:
        m = _build_metadata(seq_lens, has_init, slots, device, ci_dtype=ci_dt)
        own = (
            owned_2b
            if tr_arg is not None
            else torch.ones(B, dtype=torch.bool, device=device)
        )
        ns = torch.zeros((len(own), HALO_ROWS, D), dtype=torch.bfloat16, device=device)
        cache_before = cache.clone()
        got_y = sp_fused_sconv(
            x,
            w_arg,
            cache,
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
        )
        torch.cuda.synchronize(device)
        # sconv_cache must be strictly immutable during conv.
        assert torch.equal(cache, cache_before), f"{label}: sconv_cache mutated!"
        ref_y, ref_ns = run_torch(
            x,
            w_arg,
            cache,
            m["qsl"],
            m["cache_indices"],
            m["has_initial_state"],
            attention=a_arg,
            partial=p_arg,
            track_rows=tr_arg,
            track_mask=tm_arg,
            owned=own,
        )
        err_y = checkAllclose(
            ref_y.to(dtypes.fp32),
            got_y.to(dtypes.fp32),
            rtol=1e-2,
            atol=1e-2,
            msg=f"{label} output",
        )
        assert err_y == 0, f"{label}: output mismatch {err_y:.4%}"
        err_ns = checkAllclose(
            ref_ns.to(dtypes.fp32),
            ns.to(dtypes.fp32),
            rtol=0.0,
            atol=0.0,
            msg=f"{label} next_state",
        )
        assert err_ns == 0, f"{label}: next_state mismatch {err_ns:.4%}"
        if a_arg is not None and p_arg is None:
            # Verify -0.0 signbit preserved on channel 1000.
            assert torch.equal(
                got_y[:, 1000].view(torch.uint16), ref_y[:, 1000].view(torch.uint16)
            ), f"{label}: -0.0 signbit lost"

    # Large 4096-row resumed sequence immutability check.
    m_big = _build_metadata([4096], [True], [5], device)
    x_big = (
        (torch.randn((4096, D), generator=g, device=device) * 0.4)
        .bfloat16()
        .contiguous()
    )
    a_big = (
        (torch.randn((4096, D), generator=g, device=device) * 0.4)
        .bfloat16()
        .contiguous()
    )
    p_big = (
        (torch.randn((4096, D), generator=g, device=device) * 0.4)
        .bfloat16()
        .contiguous()
    )
    ns_big = torch.empty((1, HALO_ROWS, D), dtype=torch.bfloat16, device=device)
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
        owned=torch.ones(1, dtype=torch.bool, device=device),
        valid_rows=4096,
        attention=a_big,
        partial=p_big,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(cache, c_snap), "4096-row resumed seq mutated sconv_cache!"
    assert torch.equal(ns_big[0], x_big[-HALO_ROWS:]), "4096-row EOS state mismatch!"
    assert y_big.shape == (4096, D)


@benchmark()
def test_sp_short_conv(rows: int, dim: int, epilogue: int, track: str):
    from aiter.ops.flydsl.sp_short_conv import sp_fused_sconv

    device = torch.device("cuda", torch.cuda.current_device())
    g = torch.Generator(device=device).manual_seed(100 + rows + epilogue)
    n_rows = rows + HALO_ROWS
    seq_lens = [n_rows // 2, n_rows - n_rows // 2]
    B = len(seq_lens)
    meta = _build_metadata(seq_lens, [True, False], [2, 4], device)

    x = (
        (torch.randn((n_rows, dim), generator=g, device=device) * 0.5)
        .bfloat16()
        .contiguous()
    )
    w = (
        (torch.randn((dim, CONV_WIDTH), generator=g, device=device) * 0.25)
        .bfloat16()
        .contiguous()
    )
    cache = (
        (torch.randn((32, HALO_ROWS, dim), generator=g, device=device) * 0.25)
        .bfloat16()
        .contiguous()
    )
    attn = (
        (torch.randn((n_rows, dim), generator=g, device=device) * 0.5)
        .bfloat16()
        .contiguous()
        if epilogue != 0
        else None
    )
    partial = (
        (torch.randn((n_rows, dim), generator=g, device=device) * 0.5)
        .bfloat16()
        .contiguous()
        if epilogue == 1
        else None
    )
    trows = torch.tensor(
        [[10, 11, 12], [n_rows - 4, n_rows - 3, n_rows - 2]],
        dtype=torch.int64,
        device=device,
    )
    tmask = torch.full((B,), track == "active", dtype=torch.bool, device=device)
    owned = torch.ones(2 * B, dtype=torch.bool, device=device)
    next_state = torch.zeros(
        (2 * B, HALO_ROWS, dim), dtype=torch.bfloat16, device=device
    )
    out = torch.empty((n_rows, dim), dtype=torch.bfloat16, device=device)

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

    candidates = {
        "flydsl": lambda: sp_fused_sconv(
            x,
            w,
            cache,
            next_state,
            safe_idx=meta["safe_idx"],
            cache_mask=meta["cache_mask"],
            cu=meta["cu"],
            si=meta["si"],
            query_start_loc=meta["qsl"],
            cache_indices=meta["cache_indices"],
            has_initial_state=meta["has_initial_state"],
            owned=owned,
            valid_rows=n_rows,
            attention=attn,
            partial=partial,
            track_rows=trows,
            track_mask=tmask,
            out=out,
        )
    }

    # 4-tap FMA (8 FLOPs) + residual add (1) + scale mul (1) + epilogue adds (0/1/2).
    flops_per_elem = 10 + (0 if epilogue == 0 else 2 if epilogue == 1 else 1)
    flops = n_rows * dim * flops_per_elem
    n_tensors = 2 if epilogue == 0 else (4 if epilogue == 1 else 3)
    nbytes = n_rows * dim * 2 * n_tensors

    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        got, us = run_perftest(fn)
        err = checkAllclose(
            ref_y.to(dtypes.fp32),
            got.to(dtypes.fp32),
            rtol=1e-2,
            atol=1e-2,
            msg=f"{name}: sp_short_conv rows={rows} D={dim} epi={epilogue}",
        )
        assert err == 0, f"{name}: {err:.4%} mismatch on output"
        err_ns = checkAllclose(
            ref_ns.to(dtypes.fp32),
            next_state.to(dtypes.fp32),
            rtol=0.0,
            atol=0.0,
            msg=f"{name}: sp_short_conv next_state",
        )
        assert err_ns == 0, f"{name}: {err_ns:.4%} mismatch on next_state"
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
            si_win = si_pad[offset : offset + win_rows].contiguous()
            trows_win = (trows_t - offset).clamp(0, win_rows - 1).contiguous()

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
            a_win = a_pad[offset : offset + win_rows].contiguous()
            p_win = p_pad[offset : offset + win_rows].contiguous() if epi == 1 else None
            ns_local = torch.zeros(
                (2 * B, HALO_ROWS, D), dtype=torch.bfloat16, device=dev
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
            )
            ctx.check_error()

            # Check owned live block rows against full-row FP32 oracle.
            blk_start = 0 if rank == 0 else HALO_ROWS
            lo, hi = rank * S, min((rank + 1) * S, T)
            got_blk = y_win[blk_start : blk_start + (hi - lo)]
            err_blk = checkAllclose(
                ref_y_full[lo:hi].float(), got_blk.float(), rtol=1e-2, atol=1e-2
            )
            assert err_blk == 0, f"{case_name} rank {rank}: block err={err_blk}"

            # Reduce staged next_state across all ranks (one owner + zeros) and check vs oracle.
            ns_sum = torch.where(
                owned.view(-1, 1, 1), ns_local, torch.zeros_like(ns_local)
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
        si_cg = meta_cg["si"][offset_cg : offset_cg + win_cg].contiguous()
        owned_cg = torch.tensor([rank == world - 1], dtype=torch.bool, device=dev)

        x_cg = torch.empty((win_cg, D), dtype=torch.bfloat16, device=dev)
        a_cg = torch.randn((win_cg, D), dtype=torch.bfloat16, device=dev) * 0.3
        p_cg = torch.randn((win_cg, D), dtype=torch.bfloat16, device=dev) * 0.3
        w_cg = torch.randn((D, CONV_WIDTH), dtype=torch.bfloat16, device=dev) * 0.25
        dist.broadcast(w_cg, src=0)
        c_cg = torch.randn((16, HALO_ROWS, D), dtype=torch.bfloat16, device=dev) * 0.25
        dist.broadcast(c_cg, src=0)
        ns_cg = torch.zeros((1, HALO_ROWS, D), dtype=torch.bfloat16, device=dev)
        out_cg = torch.empty((win_cg, D), dtype=torch.bfloat16, device=dev)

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

        ref_fin, _ = run_torch(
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
        err_fin = checkAllclose(
            ref_fin[rank * S_cg : (rank + 1) * S_cg].float(),
            out_cg[blk_s : blk_s + S_cg].float(),
            rtol=1e-2,
            atol=1e-2,
        )
        assert err_fin == 0, f"CG wrap replay rank {rank}: err={err_fin}"
        dist.barrier(group=gloo)
        if rank == 0:
            aiter.logger.info("[PASS] dist 10x back-to-back CUDAGraph HALO_SLOTS wrap")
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
