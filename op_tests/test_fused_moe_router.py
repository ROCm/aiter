# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Correctness + perf for the fused MoE routing preamble.

``fused_moe_router_impl`` replaces the 4-kernel decode preamble in one launch:

    biased_grouped_topk -> moe_sorting -> fused_dynamic_mx_quant_moe_sort

The reference is that stock sequence, not a hand-written torch model, so a
mismatch means the fusion diverged from the path it is meant to replace.

topk ids and sorted rows are compared as multisets: any permutation of a given
expert's rows is a valid sort, and the fused kernel's ballot rank need not
match moe_sorting's atomic cursor. fp4 bytes and e8m0 scales must be exact.

This test can be run two ways:

1. pytest (correctness only):
   pytest op_tests/test_fused_moe_router.py -v

2. command line, as CI runs it (correctness + perf summary tables, then the
   REGRESSIONS checks the pytest wrappers share, barrier stress, and the
   bad-shape rejections):
   python op_tests/test_fused_moe_router.py -m 1,64,128 -ek 320,8
"""

import argparse
import contextlib
import itertools
import os
import sys

import pandas as pd
import pytest
import torch

import aiter
from aiter import dtypes
from aiter.fused_moe import moe_sorting
from aiter.jit.utils.chip_info import get_gfx_runtime as get_gfx
from aiter.ops.fused_moe_router import (
    fused_moe_router_impl,
    get_fused_moe_router_workspace,
)
from aiter.ops.quant import fused_dynamic_mx_quant_moe_sort
from aiter.ops.topk import biased_grouped_topk
from aiter.test_common import benchmark, run_perftest
from aiter.utility.dtypes import str2tuple

torch.set_default_device("cuda")

# The kernel is MXFP4 + gfx950 only; cols is fixed by the BlockSize*TD tiling
# the entry asserts (the cols == BlockSize * TD check in the entry).
COLS = 4096
GROUP_SIZE = 32
# Workspace sizing hint. Larger -m still works, it just allocates a
# second, bigger buffer.
WORKSPACE_MAX_TOKENS = 128
SUPPORTED = get_gfx() == "gfx950"

# Weights are renormalized by a sum reduced in a different order than the stock
# path, so they agree to fp32 rounding rather than bit-exactly.
W_TOL = 2e-6


def _skip_msg():
    return f"fused_moe_router requires gfx950, got {get_gfx()}"


def _expert_slots(E, n_shared, ep):
    """Expert-id slots the routing map spans; mirrors the C++ expert_slots."""
    return E + n_shared + (1 if (ep and n_shared) else 0)


def _make_mask(E, ep_rank, ep_size, vllm_shape=False, n_shared=0):
    """Linear expert shard, matching vLLM's determine_expert_map.

    vllm_shape reproduces the real buffer, which is E+1 long with an
    always-masked sentinel in the trailing slot (expert_map_manager.py).
    With fused shared experts it is E+n_shared+1: the shared weights are
    replicated so every rank owns those slots, and the sentinel that
    non-owning ranks park their shared row on stays masked.
    """
    n = E + n_shared + 1 if (vllm_shape or n_shared) else E
    m = torch.zeros(n, dtype=torch.int32)
    per = E // ep_size
    m[ep_rank * per : (ep_rank + 1) * per] = 1
    m[E : E + n_shared] = 1
    return m


def _append_shared(ti, tw, M, E, n_shared, shared_w, ep_rank, ep_size):
    """Reference for the kernel's shared tail.

    The owner of a token emits ``E+s`` for each shared expert; every other
    rank emits the masked sentinel, so summing the ranks' outputs yields
    exactly one copy. ``ep_size == 1`` makes every rank the owner, i.e. the
    non-EP case, where the sentinel is never used.
    """
    owner = (torch.arange(M, device=ti.device) % ep_size) == ep_rank
    ids = torch.where(
        owner.view(-1, 1),
        (E + torch.arange(n_shared, device=ti.device)).view(1, -1).expand(M, -1),
        torch.full((M, n_shared), E + n_shared, device=ti.device),
    ).to(torch.int32)
    w = torch.full((M, n_shared), shared_w, dtype=dtypes.fp32, device=tw.device)
    return torch.cat([ti, ids], dim=1), torch.cat([tw, w], dim=1)


def _deswizzle(osc, nrows):
    """Invert mx_scale_shuffle_idx so scale rows can be compared by token."""
    scale_n = COLS // GROUP_SIZE
    scalen_pad = ((scale_n + 7) // 8) * 8
    x = torch.arange(nrows).view(-1, 1)
    y = torch.arange(scale_n).view(1, -1)
    idx = (
        (x // 32 * scalen_pad) * 32
        + (y // 8) * 256
        + (y % 4) * 64
        + (x % 16) * 4
        + (y % 8) // 4 * 2
        + (x % 32) // 16
    )
    return osc.reshape(-1).view(torch.uint8)[idx.view(-1)].view(nrows, -1)


def _inputs(M, E, bias_dtype, seed):
    torch.manual_seed(seed)
    g = torch.randn(M, E, dtype=dtypes.bf16)
    h = torch.randn(M, COLS, dtype=dtypes.bf16)
    # Draw the bias in bf16 and widen, so an fp32 bias holds bf16-representable
    # values. The stock wrapper only takes it in the gating dtype, so anything
    # needing the extra mantissa would make the two paths disagree on ties for
    # a reason that is not a kernel bug. What is under test here is that the
    # fp32 dispatch reads the wider layout correctly.
    b = torch.randn(E, dtype=dtypes.bf16).to(bias_dtype)
    return g, b, h


def _run_stock(
    g,
    b,
    h,
    M,
    E,
    topk,
    unit_size,
    need_renorm,
    rsf,
    mask,
    n_shared=0,
    shared_w=1.0,
    ep_rank=0,
    ep_size=1,
):
    tw = torch.empty(M, topk, dtype=dtypes.fp32)
    ti = torch.empty(M, topk, dtype=torch.int32)
    # The stock wrapper coerces the bias to the gating dtype; the fused kernel
    # reads it as-is, so feed the reference the same values it would see.
    biased_grouped_topk(
        g,
        b.to(g.dtype),
        tw,
        ti,
        num_expert_group=1,
        topk_group=1,
        need_renorm=need_renorm,
        routed_scaling_factor=rsf,
    )
    if n_shared:
        # Appended after the renorm the stock path already did, matching where
        # the kernel writes them: the renorm must not see the shared weights.
        ti, tw = _append_shared(ti, tw, M, E, n_shared, shared_w, ep_rank, ep_size)
    topk_total = topk + n_shared
    E_tot = _expert_slots(E, n_shared, mask is not None)
    sids, sw, seids, nv, moe_buf = moe_sorting(
        ti, tw, E_tot, COLS, dtypes.bf16, block_size=unit_size, expert_mask=mask
    )
    o4, osc = fused_dynamic_mx_quant_moe_sort(
        h,
        sids,
        nv,
        token_num=M,
        topk=topk_total,
        block_size=unit_size,
        quant_dtype=dtypes.fp4x2,
        sorted_weights=sw,
    )
    return {
        "ti": ti,
        "tw": tw,
        "sids": sids,
        "sw": sw,
        "seids": seids,
        "nv": nv,
        "o4": o4,
        "osc": osc,
        "moe_buf": moe_buf,
    }


def _alloc(ref, M, topk):
    """Output buffers, poisoned so an unwritten slot cannot pass by luck."""
    return {
        "ti": torch.full((M, topk), -1, dtype=torch.int32),
        "tw": torch.zeros(M, topk, dtype=dtypes.fp32),
        "sids": torch.full_like(ref["sids"], -1),
        "sw": torch.zeros_like(ref["sw"]),
        "seids": torch.full_like(ref["seids"], -1),
        "nv": torch.zeros_like(ref["nv"]),
        "o4": torch.zeros(ref["o4"].shape, dtype=torch.uint8).view(ref["o4"].dtype),
        "osc": torch.zeros_like(ref["osc"]),
    }


def _call_fused(
    g,
    b,
    h,
    a,
    E,
    topk,
    unit_size,
    need_renorm,
    rsf,
    mask,
    moe_buf,
    n_shared=0,
    shared_w=1.0,
    ep_rank=0,
    ep_size=1,
    group_size=GROUP_SIZE,
):
    fused_moe_router_impl(
        g,
        b,
        h,
        a["ti"],
        a["tw"],
        a["sids"],
        a["sw"],
        a["seids"],
        a["nv"],
        a["o4"],
        a["osc"],
        E,
        topk,
        unit_size,
        group_size,
        need_renorm,
        rsf,
        get_fused_moe_router_workspace(g.device, max(g.shape[0], WORKSPACE_MAX_TOKENS)),
        expert_mask=mask,
        moe_buf=moe_buf,
        num_fused_shared_experts=n_shared,
        shared_expert_weight=shared_w,
        ep_rank=ep_rank,
        ep_size=ep_size,
    )


def _compare(ref, got, M, topk, unit_size):
    """Return {metric: error count or magnitude}; all zero means pass."""
    errs = {}
    # NaN passes every `> W_TOL` check and vanishes inside max(), so count
    # non-finite live weights before any maxima are taken.
    nv_live = min(max(int(got["nv"][0]), 0), got["sw"].numel())
    errs["nonfinite_err"] = int((~torch.isfinite(got["tw"])).sum()) + int(
        (~torch.isfinite(got["sw"][:nv_live])).sum()
    )

    # topk: per-token set of (expert -> weight). Selection order within a token
    # is free, the weight attached to each expert is not.
    rset = {
        (r, int(e)): float(w)
        for r in range(M)
        for e, w in zip(ref["ti"][r].tolist(), ref["tw"][r].tolist())
    }
    gset = {
        (r, int(e)): float(w)
        for r in range(M)
        for e, w in zip(got["ti"][r].tolist(), got["tw"][r].tolist())
    }
    errs["topk_id_err"] = len(set(rset) ^ set(gset))
    errs["topk_w_err"] = (
        max((abs(rset[k] - gset[k]) for k in rset.keys() & gset.keys()), default=0.0)
        if rset
        else 0.0
    )

    nv_r, nv_g = int(ref["nv"][0]), int(got["nv"][0])
    errs["num_valid_err"] = int(nv_r != nv_g) + int(
        int(ref["nv"][1]) != int(got["nv"][1])
    )
    if nv_r != nv_g:
        # Everything downstream is indexed by num_valid; comparing past a
        # disagreement reports noise, so stop here.
        errs.update(sorted_id_err=-1, sorted_w_err=-1, fp4_err=-1, scale_err=-1)
        return errs

    if nv_r == 0:
        # Under EP a rank can own no expert any token routed to. Nothing is
        # written, and both sides agreeing on that is the whole check.
        errs.update(
            expert_id_err=0, sorted_id_err=0, sorted_w_err=0.0, fp4_err=0, scale_err=0
        )
        return errs

    nblk = nv_r // unit_size
    errs["expert_id_err"] = int(
        not torch.equal(ref["seids"][:nblk], got["seids"][:nblk])
    )

    rs, gs = ref["sids"][:nv_r].tolist(), got["sids"][:nv_r].tolist()
    rw, gw = ref["sw"][:nv_r].tolist(), got["sw"][:nv_r].tolist()
    bad_id, dw = 0, 0.0
    for blk in range(nblk):
        s = slice(blk * unit_size, (blk + 1) * unit_size)
        a, c = sorted(zip(rs[s], rw[s])), sorted(zip(gs[s], gw[s]))
        if [x[0] for x in a] != [x[0] for x in c]:
            bad_id += 1
        else:
            dw = max(dw, max((abs(x[1] - y[1]) for x, y in zip(a, c)), default=0.0))
    errs["sorted_id_err"] = bad_id
    errs["sorted_w_err"] = dw

    # Only rows the sort references are defined: under EP most tokens route to
    # no local expert and neither path writes their out_fp4 row.
    r4 = ref["o4"].view(torch.uint8).view(M, -1)
    g4 = got["o4"].view(torch.uint8).view(M, -1)
    live = torch.zeros(M, dtype=torch.bool)
    tok = ref["sids"][:nv_r] & 0xFFFFFF
    live[tok[tok < M].long()] = True
    errs["fp4_err"] = int((r4[live] != g4[live]).sum().item())

    # The swizzled scale buffer is only defined below num_valid, and which token
    # owns a row is permutation-dependent. Deswizzle both, then compare each
    # side's row against the scale its own sorted_ids says it should carry.
    sr = _deswizzle(ref["osc"], nv_r)
    sg = _deswizzle(got["osc"], nv_r)
    tok_r = (ref["sids"][:nv_r] & 0xFFFFFF).clamp(max=M)
    tok_g = (got["sids"][:nv_r] & 0xFFFFFF).clamp(max=M)
    want = torch.zeros(M + 1, COLS // GROUP_SIZE, dtype=torch.uint8)
    real = tok_r < M
    want[tok_r[real].long()] = sr[real]
    errs["scale_err"] = int((sg != want[tok_g.long()]).sum().item())
    return errs


def _run_case(
    M,
    E,
    topk,
    unit_size,
    bias_dtype,
    need_renorm,
    rsf,
    ep,
    use_moe_buf,
    seed=None,
    n_shared=0,
    shared_w=1.0,
):
    """One config, correctness only. Returns the error dict."""
    mask = None
    ep_rank, ep_size = 0, 1
    if ep is not None:
        ep_rank, ep_size = ep[0], ep[1]
        mask = _make_mask(E, ep_rank, ep_size, vllm_shape=ep[2], n_shared=n_shared)
    g, b, h = _inputs(M, E, bias_dtype, M if seed is None else seed)
    shared = {
        "n_shared": n_shared,
        "shared_w": shared_w,
        "ep_rank": ep_rank,
        "ep_size": ep_size,
    }
    ref = _run_stock(g, b, h, M, E, topk, unit_size, need_renorm, rsf, mask, **shared)
    topk_total = topk + n_shared
    got = _alloc(ref, M, topk_total)
    moe_buf = None
    if use_moe_buf:
        # Poisoned: the kernel is supposed to zero it while routing runs.
        moe_buf = torch.full_like(ref["moe_buf"], 7.0)
    _call_fused(
        g,
        b,
        h,
        got,
        E,
        topk,
        unit_size,
        need_renorm,
        rsf,
        mask,
        moe_buf,
        **shared,
    )
    torch.cuda.synchronize()
    errs = _compare(ref, got, M, topk_total, unit_size)
    errs["moe_buf_err"] = int((moe_buf != 0).sum().item()) if use_moe_buf else 0
    return errs, (g, b, h, ref, got, mask)


def _failed(errs):
    return any((v > W_TOL if k.endswith("_w_err") else v != 0) for k, v in errs.items())


def _pin_path(fused):
    """Pin the launch path. The host picks by token count otherwise, so a sweep
    over M would silently stop exercising the barrier above kSplitMinTokens.

    The env var is the crossover itself, so pinning means moving it out of
    reach on either side.
    """
    os.environ["AITER_MOE_ROUTING_SPLIT"] = "2147483647" if fused else "0"


def _unpin_path():
    os.environ.pop("AITER_MOE_ROUTING_SPLIT", None)


def _fill_pat(t, tag):
    """Fill with a pattern that is wrong in every interpretation.

    Zero and -1 are both plausible values for these buffers, so poisoning with
    them lets an unwritten slot pass by luck. 0x7f is a large positive int32, a
    huge float, and a nonzero e8m0 exponent byte.
    """
    t.view(torch.uint8).fill_(0x7F if tag % 2 == 0 else 0xA5)
    return t


def _alloc_poisoned(ref, M, topk, tag=0):
    """Output buffers filled with allocator-garbage rather than clean values."""
    a = _alloc(ref, M, topk)
    for k in ("ti", "tw", "sids", "sw", "seids", "nv", "o4", "osc"):
        _fill_pat(a[k], tag)
    # num_valid is read as a count; garbage is not a meaningful start state and
    # the kernel unconditionally overwrites it.
    a["nv"].zero_()
    return a


def _tail_errs(got, M, topk, unit_size, ctx):
    """Check the region past num_valid against the kernel's own contract.

    NOT against stock: stock leaves that region untouched, so it holds whatever
    the allocator handed it. The fused kernel deliberately does more, because
    the downstream stage-1 GEMM reads an id per block before it consults
    num_valid_ids. Contract: sorted_ids = pack_id(M, topk),
    sorted_weights = 0, sorted_expert_ids = 0.

    The boundary is the kernel's OWN num_valid, not stock's: under a gating tie
    the two elect different experts, which shifts per-expert padding and makes
    the two values legitimately differ. num_valid agreement is _compare's job.
    """
    fails = []
    nv = int(got["nv"][0])
    sentinel = (M & 0xFFFFFF) | ((topk & 0xFF) << 24)
    checks = (
        ("sorted_ids", got["sids"][nv:], sentinel),
        ("sorted_weights", got["sw"][nv:], 0.0),
        ("sorted_expert_ids", got["seids"][nv // unit_size :], 0),
    )
    for name, buf, want in checks:
        if buf.numel() == 0:
            continue
        n = int((buf != want).sum())
        if n:
            fails.append(
                f"{ctx}: {name} tail has {n}/{buf.numel()} slots "
                f"!= {want} (first: {buf[buf != want][0].item()})"
            )
    return fails


def _tie_free_bias(E):
    """A bias with E distinct values, so the top-k boundary is never a tie.

    With a zero or coarse bias the boundary score genuinely ties for some
    tokens, and the two paths then pick different experts of equal weight --
    both correct. Measured: 4 of 64 tokens tie at E=320. Breaking ties is what
    makes the rest of the input space assertable; ties get their own test.
    """
    return (torch.arange(E, dtype=torch.float32) * 1e-3).to(dtypes.bf16)


@benchmark()
def bench_fused_moe_router(
    M, E, topk, unit_size, bias_dtype, need_renorm, rsf, ep_label, use_moe_buf
):
    if not SUPPORTED:
        return {}
    ep = {
        "noEP": None,
        "EP_r0": (0, 4, False),
        "EP_r2": (2, 4, False),
        "EP_vllm": (2, 4, True),
    }[ep_label]
    errs, (g, b, h, _ref, got, mask) = _run_case(
        M, E, topk, unit_size, bias_dtype, need_renorm, rsf, ep, use_moe_buf
    )
    # Stock moe_sorting zero-fills moe_buf, so the fused side has to as well.
    moe_buf = torch.empty_like(_ref["moe_buf"])

    _, fused_us = run_perftest(
        _call_fused,
        g,
        b,
        h,
        got,
        E,
        topk,
        unit_size,
        need_renorm,
        rsf,
        mask,
        moe_buf,
        num_iters=10,
        num_warmup=2,
    )
    _, stock_us = run_perftest(
        _run_stock,
        g,
        b,
        h,
        M,
        E,
        topk,
        unit_size,
        need_renorm,
        rsf,
        mask,
        num_iters=10,
        num_warmup=2,
    )
    return {
        "fused_us": fused_us,
        "stock_us": stock_us,
        "uplift": stock_us / fused_us if fused_us else 0.0,
        **errs,
    }


@benchmark()
def bench_barrier_stress(M_list, E, topk, unit_size, iters):
    """Hammer the self-resetting grid barrier.

    The semaphore is a process-wide static that is zeroed once and then relies
    on the sense flip to rearm (see the workspace layout note in the entry). A
    flip bug does not show up in a single launch -- it poisons the *next* one. So: force the
    fused path at every M, queue many launches back to back with no host sync,
    and vary M between them so the barrier's participant count changes while
    the semaphore still carries the previous launch's state.
    """
    if not SUPPORTED:
        return {}
    prev = os.environ.get("AITER_MOE_ROUTING_SPLIT")
    # Crossover out of reach: force the barrier at every M.
    os.environ["AITER_MOE_ROUTING_SPLIT"] = "2147483647"
    try:
        # Precompute references, one per M, while nothing else is in flight.
        refs = {}
        for M in M_list:
            g, b, h = _inputs(M, E, dtypes.bf16, M)
            refs[M] = (
                g,
                b,
                h,
                _run_stock(g, b, h, M, E, topk, unit_size, True, 1.0, None),
            )
        torch.cuda.synchronize()

        # Queue everything with no sync in between, each into its own buffers so
        # a late writer from a previous launch is visible rather than overwritten.
        outs = []
        for i in range(iters):
            M = M_list[i % len(M_list)]
            g, b, h, ref = refs[M]
            got = _alloc(ref, M, topk)
            _call_fused(g, b, h, got, E, topk, unit_size, True, 1.0, None, None)
            outs.append((M, ref, got))
        torch.cuda.synchronize()

        bad = 0
        for M, ref, got in outs:
            if _failed(_compare(ref, got, M, topk, unit_size)):
                bad += 1
        return {"launches": len(outs), "stress_err": bad}
    finally:
        if prev is None:
            os.environ.pop("AITER_MOE_ROUTING_SPLIT", None)
        else:
            os.environ["AITER_MOE_ROUTING_SPLIT"] = prev


def _expect_raises(fn, what):
    try:
        fn()
    except (RuntimeError, AssertionError):
        return 0
    print(f"ERROR: {what} was accepted, expected a check to fire")
    return 1


def check_rejects_bad_shapes(E=320, topk=8, unit_size=16):
    """The entry must reject what it cannot serve instead of mis-routing."""
    if not SUPPORTED:
        return 0
    M = 16
    g, b, h = _inputs(M, E, dtypes.bf16, 0)
    ref = _run_stock(g, b, h, M, E, topk, unit_size, True, 1.0, None)
    got = _alloc(ref, M, topk)
    bad = 0

    h_narrow = torch.randn(M, COLS // 2, dtype=dtypes.bf16)
    bad += _expect_raises(
        lambda: _call_fused(
            g, b, h_narrow, got, E, topk, unit_size, True, 1.0, None, None
        ),
        f"cols={COLS // 2}",
    )
    g_wide = torch.randn(M, 1024, dtype=dtypes.bf16)
    b_wide = torch.randn(1024, dtype=dtypes.bf16)
    bad += _expect_raises(
        lambda: _call_fused(
            g_wide, b_wide, h, got, 1024, topk, unit_size, True, 1.0, None, None
        ),
        "num_experts=1024",
    )
    bad += _expect_raises(
        lambda: _call_fused(g, b, h, got, E, topk, 24, True, 1.0, None, None),
        "unit_size=24 (not a power of two)",
    )
    bad += _expect_raises(
        lambda: _call_fused(
            g, b.to(torch.float16), h, got, E, topk, unit_size, True, 1.0, None, None
        ),
        "fp16 correction bias",
    )

    # Everything the entry reinterpret_casts: a wrong dtype or a strided view
    # would otherwise be read as bf16 at the wrong offsets.
    for name, gg, hh in (
        ("fp16 gating", g.to(torch.float16), h),
        ("fp16 hidden", g, h.to(torch.float16)),
        # [:, :COLS] of a 2*COLS-wide tensor: right shape, wrong row stride.
        ("non-contiguous gating", torch.randn(M, 2 * E, dtype=dtypes.bf16)[:, :E], h),
        (
            "non-contiguous hidden",
            g,
            torch.randn(M, 2 * COLS, dtype=dtypes.bf16)[:, :COLS],
        ),
    ):
        bad += _expect_raises(
            lambda gg=gg, hh=hh: _call_fused(
                gg, b, hh, got, E, topk, unit_size, True, 1.0, None, None
            ),
            name,
        )

    bad += _expect_raises(
        lambda: _call_fused(
            g, b, h[: M - 1], got, E, topk, unit_size, True, 1.0, None, None
        ),
        "hidden with fewer tokens than gating",
    )

    # The kernel indexes gating at token * num_experts and reads bias[e], so a
    # gating row or bias shorter than num_experts is an out-of-bounds read.
    for name, gg, bb, hh in (
        (
            f"gating [{M}, {E - 1}] with num_experts={E}",
            g[:, : E - 1].contiguous(),
            b,
            h,
        ),
        (f"{E - 1}-element bias", g, b[: E - 1].contiguous(), h),
        ("2-D bias", g, b.view(1, E), h),
        ("1-D gating", g.reshape(-1), b, h),
        ("3-D hidden", g, b, h.view(M, 1, COLS)),
    ):
        bad += _expect_raises(
            lambda gg=gg, bb=bb, hh=hh: _call_fused(
                gg, bb, hh, got, E, topk, unit_size, True, 1.0, None, None
            ),
            name,
        )

    bad += _expect_raises(
        lambda: _call_fused(
            g, b, h, got, E, topk, unit_size, True, 1.0, None, None, group_size=0
        ),
        "group_size=0",
    )

    # Phase 3 writes through num_valid, so outputs must hold the worst case,
    # rounded up to whole blocks for stage1; one element short must be refused.
    rows = -(-(M * topk + E * unit_size - topk) // unit_size) * unit_size
    scale_n_pad = (COLS // GROUP_SIZE + 7) // 8 * 8
    need = {
        "sids": rows,
        "sw": rows,
        "osc": (got["sids"].numel() + 31) // 32 * 32 * scale_n_pad,
    }
    for key, n in need.items():
        short = dict(got)
        short[key] = got[key].reshape(-1)[: n - 1]
        bad += _expect_raises(
            lambda short=short: _call_fused(
                g, b, h, short, E, topk, unit_size, True, 1.0, None, None
            ),
            f"undersized {key}",
        )

    # A foreign pointer passes every dtype check, so the device must be checked.
    bad += _expect_raises(
        lambda: _call_fused(
            g, b.cpu(), h, got, E, topk, unit_size, True, 1.0, None, None
        ),
        "CPU correction bias",
    )
    return bad


# ---------------------------------------------------------------------------
# Regressions the random-input sweep cannot reach. Each check_* returns a list
# of failure messages; REGRESSIONS holds the cases, so the script entry (what
# CI runs) and the pytest wrappers below exercise the same code.
# ---------------------------------------------------------------------------


def _err_fails(errs, ctx):
    bad = {
        k: v for k, v in errs.items() if (v > W_TOL if k.endswith("_w_err") else v != 0)
    }
    return [f"{ctx}: {bad}"] if bad else []


def _cases(**axes):
    """Cartesian product of the named axes, as kwargs dicts."""
    return [dict(zip(axes, v)) for v in itertools.product(*axes.values())]


@contextlib.contextmanager
def _path_pinned(fused):
    """Pin the launch path for the block; None leaves the host's choice."""
    if fused is None:
        yield
        return
    _pin_path(fused)
    try:
        yield
    finally:
        _unpin_path()


# Logits this negative underflow every selected sigmoid to 0, so the renorm sum
# is 0. Stock zeroes the weights instead of dividing by it.
def check_zero_renorm_sum(M, fused):
    E, topk, unit_size = 320, 8, 16
    g = torch.full((M, E), -100.0, dtype=dtypes.bf16)
    b = _tie_free_bias(E)
    h = torch.ones(M, COLS, dtype=dtypes.bf16)
    ref = _run_stock(g, b, h, M, E, topk, unit_size, True, 1.0, None)
    got = _alloc_poisoned(ref, M, topk, M)
    with _path_pinned(fused):
        _call_fused(g, b, h, got, E, topk, unit_size, True, 1.0, None, None)
        torch.cuda.synchronize()
    return _err_fails(_compare(ref, got, M, topk, unit_size), f"M={M} fused={fused}")


def check_nonfinite_rejected():
    """NaN weights must fail the shared checker even where stock is zero."""
    M, E, topk, unit_size = 4, 320, 8, 16
    g, b, h = _inputs(M, E, dtypes.bf16, M)
    ref = _run_stock(g, b, h, M, E, topk, unit_size, True, 1.0, None)
    fails = []
    for key in ("tw", "sw"):
        got = {k: v.clone() for k, v in ref.items()}
        got[key][0] = float("nan")
        errs = _compare(ref, got, M, topk, unit_size)
        if not (errs["nonfinite_err"] > 0 and _failed(errs) and _err_fails(errs, key)):
            fails.append(f"NaN in {key} passed the checker: {errs}")
    return fails


# fused_moe_router allocates its own sorted buffers rather than taking
# moe_sorting's, and every other test reuses stock-sized ones, so only this one
# sees its sizing. topk=8 with M=2/7/33 puts M*topk + E*unit - topk off a block
# boundary, where an unrounded sorted_ids ends inside the last block stage1 reads.
def check_router_buffers(M, unit_size, ep, n_shared, fused):
    from aiter.fused_moe import _fused_moe_router_buffers

    E, topk = 320, 8
    topk_total = topk + n_shared
    mask, shared = None, {"n_shared": n_shared}
    if ep is not None:
        mask = _make_mask(E, ep[0], ep[1], vllm_shape=ep[2], n_shared=n_shared)
        shared.update(ep_rank=ep[0], ep_size=ep[1])
    g, b, h = _inputs(M, E, dtypes.bf16, M)
    ref = _run_stock(g, b, h, M, E, topk, unit_size, True, 1.0, mask, **shared)

    keys = ("ti", "tw", "sids", "sw", "seids", "nv", "o4", "osc")
    bufs = _fused_moe_router_buffers(
        M,
        topk_total,
        _expert_slots(E, n_shared, mask is not None),
        unit_size,
        COLS,
        GROUP_SIZE,
        g.device,
    )
    got = {k: _fill_pat(t, 0) for k, t in zip(keys, bufs)}
    got["nv"].zero_()
    ctx = f"fused={fused} M={M} u={unit_size} ep={ep} n_shared={n_shared}"
    fails = []
    if got["sids"].numel() != got["seids"].numel() * unit_size:
        fails.append(
            f"{ctx}: sorted_ids has {got['sids'].numel()} rows for "
            f"{got['seids'].numel()} blocks of {unit_size}"
        )
    for k in ("sids", "sw", "seids"):
        if got[k].shape != ref[k].shape:
            fails.append(
                f"{ctx}: {k} is {tuple(got[k].shape)}, "
                f"stock moe_sorting gives {tuple(ref[k].shape)}"
            )
    if fails:
        return fails

    with _path_pinned(fused):
        _call_fused(g, b, h, got, E, topk, unit_size, True, 1.0, mask, None, **shared)
        torch.cuda.synchronize()
    fails += _err_fails(_compare(ref, got, M, topk_total, unit_size), ctx)
    fails += _tail_errs(got, M, topk_total, unit_size, ctx)
    return fails


# The workspace is allocated by host code that runs only at capture time, so
# its pointer is baked into the replayed launch. get_fused_moe_router_workspace
# retains the buffer for the life of the process; a caller that allocated its
# own and dropped it would leave the graph replaying through freed memory.
# Capture small then large on ONE stream (the order and the key vLLM uses) and
# require the small graph to keep replaying correctly.
def check_graph_replay_growth():
    E, topk, unit_size = 320, 8, 16
    keys = ("ti", "tw", "sids", "sw", "seids", "nv", "o4", "osc")
    stream = torch.cuda.Stream()
    # One pool shared by every capture, as vLLM does: a private per-graph pool
    # is never handed out, so a freed block could not be reused and the check
    # would pass vacuously.
    pool = torch.cuda.graph_pool_handle()
    graphs = {}
    for M in (16, 128):
        g, b, h = _inputs(M, E, dtypes.bf16, M)
        ref = _run_stock(g, b, h, M, E, topk, unit_size, True, 1.0, None)
        got = _alloc_poisoned(ref, M, topk, M)
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            _call_fused(g, b, h, got, E, topk, unit_size, True, 1.0, None, None)
        torch.cuda.current_stream().wait_stream(warm)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool, stream=stream):
            _call_fused(g, b, h, got, E, topk, unit_size, True, 1.0, None, None)
        torch.cuda.synchronize()
        # Retain the inputs: a replay reads them, so letting them be freed
        # hands the replay recycled memory and makes it nondeterministic.
        graphs[M] = (graph, ref, got, (g, b, h))

    fails = []
    for M, (graph, ref, got, _keep) in graphs.items():
        for r in range(8):
            for k in keys:
                _fill_pat(got[k], r)
            got["nv"].zero_()
            graph.replay()
            torch.cuda.synchronize()
            ctx = f"M={M} replay {r} after growing to 128"
            fails += _err_fails(_compare(ref, got, M, topk, unit_size), ctx)
            fails += _tail_errs(got, M, topk, unit_size, ctx)
    return fails


# Fused shared experts. The full matrix is {non-EP, EP} x {n_shared 0, 1}:
# without EP every token owns its shared rows; with EP ownership round-robins
# so the post-MoE all-reduce sees exactly one copy.
def check_shared(M, ep, fused):
    with _path_pinned(fused):
        errs, _ = _run_case(
            M, 320, 8, 16, dtypes.bf16, True, 1.0, ep, False, n_shared=1
        )
    return _err_fails(errs, f"fused={fused} M={M} ep={ep} n_shared=1")


# The shared weight is not renormalized and not scaled by rsf: the kernel
# writes it after the renorm block, so a routed-weight change must not move it.
def check_shared_weight_untouched(need_renorm, rsf, shared_w):
    M, E, topk = 64, 320, 8
    errs, (_g, _b, _h, _ref, got, _m) = _run_case(
        M,
        E,
        topk,
        16,
        dtypes.bf16,
        need_renorm,
        rsf,
        None,
        False,
        n_shared=1,
        shared_w=shared_w,
    )
    ctx = f"renorm={need_renorm} rsf={rsf} w={shared_w}"
    fails = _err_fails(errs, ctx)
    tail = got["tw"][:, topk:]
    if not torch.allclose(tail, torch.full_like(tail, shared_w)):
        fails.append(f"{ctx}: shared weights moved: {tail.flatten()[:8].tolist()}")
    return fails


# The property the round-robin exists for: summed over every rank, each token
# contributes exactly one row per shared expert. Anything else means the
# post-MoE all-reduce double-counts (or drops) the shared output.
# M=3 leaves the high ranks owning nothing, M=33 leaves a ragged tail; M=128
# is divisible by every ep_size here and so exercises neither.
def check_shared_no_double_count(ep_size, M):
    E, topk, unit_size, n_shared = 320, 8, 16, 1
    g, b, h = _inputs(M, E, dtypes.bf16, 0)
    counts = torch.zeros(M, n_shared, dtype=torch.int64, device="cpu")
    ctx = f"ep_size={ep_size} M={M}"
    for ep_rank in range(ep_size):
        mask = _make_mask(E, ep_rank, ep_size, n_shared=n_shared)
        shared = (n_shared, 1.0, ep_rank, ep_size)
        ref = _run_stock(g, b, h, M, E, topk, unit_size, True, 1.0, mask, *shared)
        got = _alloc_poisoned(ref, M, topk + n_shared, ep_rank)
        _call_fused(g, b, h, got, E, topk, unit_size, True, 1.0, mask, None, *shared)
        torch.cuda.synchronize()
        tail = got["ti"][:, topk:]
        # Every emitted id is either this rank's owned shared slot or the
        # sentinel; nothing else is a legal value for the shared lanes.
        want = E + torch.arange(n_shared, device=tail.device).view(1, -1)
        if not bool(((tail == want) | (tail == E + n_shared)).all()):
            return [
                f"{ctx} rank {ep_rank}: illegal shared ids {tail.flatten().tolist()}"
            ]
        counts += (tail == want).to(torch.int64).cpu()
    if not bool((counts == 1).all()):
        return [
            (
                f"{ctx}: shared rows per token min={int(counts.min())} "
                f"max={int(counts.max())}, expected exactly 1"
            )
        ]
    return []


# n_shared == 0 must reach the same instantiation as before the feature
# existed: the shared lanes fold out and nothing about the output moves.
def check_nshared_zero_unchanged(M, ep):
    E, topk, unit_size = 320, 8, 16
    mask = None if ep is None else _make_mask(E, ep[0], ep[1], vllm_shape=ep[2])
    g, b, h = _inputs(M, E, dtypes.bf16, M)
    ref = _run_stock(g, b, h, M, E, topk, unit_size, True, 1.0, mask)
    keys = ("ti", "tw", "sids", "sw", "seids", "nv", "o4", "osc")
    outs = []
    # Defaulted vs explicitly-zero shared args, and under ep_size 1 either way.
    for kwargs in ({}, {"n_shared": 0, "shared_w": 1.0, "ep_rank": 0, "ep_size": 1}):
        got = _alloc_poisoned(ref, M, topk, M)
        _call_fused(g, b, h, got, E, topk, unit_size, True, 1.0, mask, None, **kwargs)
        torch.cuda.synchronize()
        outs.append({k: got[k].clone() for k in keys})
    ctx = f"M={M} ep={ep}"
    fails = [
        f"{ctx}: explicit zero-shared args changed {k}"
        for k in keys
        if not torch.equal(outs[0][k], outs[1][k])
    ]
    return fails + _err_fails(_compare(ref, outs[0], M, topk, unit_size), ctx)


def check_shared_tail_fill(M, unit_size, fused):
    topk, n_shared = 8, 1
    with _path_pinned(fused):
        _, (_g, _b, _h, _ref, got, _m) = _run_case(
            M, 320, topk, unit_size, dtypes.bf16, True, 1.0, None, False, n_shared=1
        )
    ctx = f"fused={fused} M={M} u={unit_size} n_shared={n_shared}"
    return _tail_errs(got, M, topk + n_shared, unit_size, ctx)


_FUSED_SPLIT = [True, False]
REGRESSIONS = {
    "zero_renorm_sum": (
        check_zero_renorm_sum,
        _cases(M=[1, 104], fused=_FUSED_SPLIT),
    ),
    "nonfinite_rejected": (check_nonfinite_rejected, [{}]),
    "router_buffers": (
        check_router_buffers,
        [
            dict(c, ep=ep, n_shared=n_shared)
            for c in _cases(M=[2, 7, 33], unit_size=[16, 32, 128], fused=_FUSED_SPLIT)
            for ep, n_shared in [(None, 0), ((2, 4, True), 1)]
        ],
    ),
    "graph_replay_growth": (check_graph_replay_growth, [{}]),
    # 103/104 straddle the fused/split crossover; the EP cases pin both paths.
    "shared": (
        check_shared,
        _cases(M=[1, 8, 33, 64, 103, 104, 128], ep=[None], fused=[None])
        + _cases(
            M=[1, 33, 128],
            ep=[(0, 4, True), (2, 4, True), (3, 4, True), (0, 1, True)],
            fused=_FUSED_SPLIT,
        ),
    ),
    "shared_weight_untouched": (
        check_shared_weight_untouched,
        [
            {"need_renorm": n, "rsf": r, "shared_w": w}
            for n, r in [(True, 1.0), (True, 2.5), (False, 2.5)]
            for w in [1.0, 0.4]
        ],
    ),
    "shared_no_double_count": (
        check_shared_no_double_count,
        _cases(ep_size=[1, 2, 4, 8], M=[3, 33, 128]),
    ),
    "nshared_zero_unchanged": (
        check_nshared_zero_unchanged,
        _cases(M=[1, 64, 128], ep=[None, (2, 4, True)]),
    ),
    "shared_tail_fill": (
        check_shared_tail_fill,
        _cases(M=[1, 23, 64, 128], unit_size=[16, 32, 128], fused=_FUSED_SPLIT),
    ),
}


def _case_id(case):
    return "-".join(f"{k}={v}" for k, v in case.items()) or "default"


@benchmark()
def bench_regression(check, case):
    if not SUPPORTED:
        return {}
    fails = REGRESSIONS[check][0](**case)
    for f in fails:
        print(f"ERROR: {check}: {f}")
    return {"regression_err": len(fails)}


# ---------------------------------------------------------------------------
# pytest entry points (correctness only; the CLI below adds perf + sweeps)
# ---------------------------------------------------------------------------

pytestmark = pytest.mark.skipif(not SUPPORTED, reason=_skip_msg())


def _assert_ok(errs, ctx):
    fails = _err_fails(errs, ctx)
    assert not fails, fails[0]


def _regression(name):
    return pytest.mark.parametrize(
        "case", REGRESSIONS[name][1], ids=[_case_id(c) for c in REGRESSIONS[name][1]]
    )


# 103/104/105 straddle kSplitMinTokens, where the host switches from the fused
# barrier to a two-launch split. 23 is the phase-3 case where a truncated
# rows-per-block would leave a tail of rows owned by no block.
@pytest.mark.parametrize("M", [1, 8, 23, 32, 33, 64, 100, 103, 104, 105, 128])
@pytest.mark.parametrize("ep", [None, (0, 4, False), (2, 4, False), (2, 4, True)])
def test_tokens_and_ep(M, ep):
    errs, _ = _run_case(M, 320, 8, 16, dtypes.bf16, True, 1.0, ep, False)
    _assert_ok(errs, f"M={M} ep={ep}")


@pytest.mark.parametrize("unit_size", [16, 32, 64, 128])
@pytest.mark.parametrize("M", [1, 64, 128])
def test_unit_size(M, unit_size):
    errs, _ = _run_case(M, 320, 8, unit_size, dtypes.bf16, True, 1.0, None, False)
    _assert_ok(errs, f"M={M} unit_size={unit_size}")


@pytest.mark.parametrize("E,topk", [(256, 1), (256, 2), (320, 8), (512, 8)])
@pytest.mark.parametrize("M", [1, 64, 128])
def test_experts_and_topk(M, E, topk):
    errs, _ = _run_case(M, E, topk, 16, dtypes.bf16, True, 1.0, None, False)
    _assert_ok(errs, f"M={M} E={E} topk={topk}")


@pytest.mark.parametrize("need_renorm", [True, False])
@pytest.mark.parametrize("rsf", [1.0, 2.5])
def test_renorm_and_scaling(need_renorm, rsf):
    errs, _ = _run_case(64, 320, 8, 16, dtypes.bf16, need_renorm, rsf, None, False)
    _assert_ok(errs, f"need_renorm={need_renorm} rsf={rsf}")


# The entry dispatches on the real bias dtype rather than coercing it, because
# reading fp32 through the bf16 layout would silently mis-route.
@pytest.mark.parametrize("bias_dtype", [dtypes.bf16, dtypes.fp32])
def test_bias_dtype(bias_dtype):
    errs, _ = _run_case(64, 320, 8, 16, bias_dtype, True, 1.0, None, False)
    _assert_ok(errs, f"bias_dtype={bias_dtype}")


# moe_buf reaches the entry unzeroed, so correctness rests on the kernel
# writing every element. _run_case poisons it and _compare requires it clear,
# over the shapes that change the block mapping: shared slots widen topk, EP
# parks non-owners on the sentinel.
@pytest.mark.parametrize("M", [1, 64, 128])
@pytest.mark.parametrize(
    "ep,n_shared", [(None, 0), (None, 1), ((2, 4, True), 0), ((2, 4, True), 1)]
)
def test_moe_buf_zero_fill(M, ep, n_shared):
    errs, _ = _run_case(
        M, 320, 8, 16, dtypes.bf16, True, 1.0, ep, True, n_shared=n_shared
    )
    _assert_ok(errs, f"M={M} ep={ep} n_shared={n_shared} moe_buf")


def test_barrier_rearms():
    r = bench_barrier_stress([1, 33, 64, 100, 128], 320, 8, 16, 64)
    assert r.get("stress_err", 0) == 0, r


def test_bad_shapes_rejected():
    assert check_rejects_bad_shapes() == 0


# The override is a token count, so it must reject a value that only looks
# boolean: atoi("true") == 0 would silently mean "split at every M".
def test_split_override_rejects_non_numeric():
    M, E, topk, unit_size = 16, 320, 8, 16
    g, b, h = _inputs(M, E, dtypes.bf16, 0)
    ref = _run_stock(g, b, h, M, E, topk, unit_size, True, 1.0, None)
    got = _alloc(ref, M, topk)
    prev = os.environ.get("AITER_MOE_ROUTING_SPLIT")
    os.environ["AITER_MOE_ROUTING_SPLIT"] = "true"
    try:
        with pytest.raises(RuntimeError, match="AITER_MOE_ROUTING_SPLIT"):
            _call_fused(g, b, h, got, E, topk, unit_size, True, 1.0, None, None)
    finally:
        if prev is None:
            os.environ.pop("AITER_MOE_ROUTING_SPLIT", None)
        else:
            os.environ["AITER_MOE_ROUTING_SPLIT"] = prev


# An explicit out dtype overrides hidden_states.dtype, so a bf16 input can
# still resolve to fp16 and reach the bf16-only moe_buf clear.
def test_fp16_out_dtype_unsupported():
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe_router_supported

    M, E, topk = 16, 320, 8
    h = torch.randn(M, COLS, dtype=dtypes.bf16)
    w1 = torch.empty(E, 512, COLS // 2, dtype=dtypes.fp4x2)
    w2 = torch.empty(E, COLS, 128, dtype=dtypes.fp4x2)
    assert not fused_moe_router_supported(
        h,
        w1,
        w2,
        topk,
        quant_type=QuantType.per_1x32.value,
        activation=ActivationType.Silu.value,
        dtype=dtypes.fp16,
    )


# fused_moe_router hands fused_moe_2stages both _metadata and prequantized_a1, so
# main's own A-preparation is skipped; configs that need anything other than
# sorted MXFP4 A must be declined.
def test_metadata_gate_rejects_non_prequant_stage1():
    import functools
    from dataclasses import replace

    from aiter.fused_moe import (
        AUX_SORT_OPUS,
        MOEMetadata,
        _fused_moe_router_tuned_cfg_supported,
        _mxfp4_a4w4_stage1_fw,
    )

    ok = MOEMetadata(stage1=None, stage2=None, block_m=32, ksplit=0)
    assert _fused_moe_router_tuned_cfg_supported(ok, is_shuffled=True)
    for name, md, shuffled in (
        ("run_1stage", replace(ok, run_1stage=True), True),
        ("flat", replace(ok, flat=True), True),
        ("output_aux", replace(ok, output_aux=AUX_SORT_OPUS), True),
        ("no prequant", replace(ok, prequant=False), True),
        ("shuffled ksplit", replace(ok, ksplit=2), True),
    ):
        assert not _fused_moe_router_tuned_cfg_supported(md, shuffled), name
    # ksplit only takes bf16 A on the shuffled path.
    assert _fused_moe_router_tuned_cfg_supported(
        replace(ok, ksplit=2), is_shuffled=False
    )

    a4w4 = replace(ok, stage1=functools.partial(_mxfp4_a4w4_stage1_fw))
    assert _fused_moe_router_tuned_cfg_supported(a4w4, True)
    assert not _fused_moe_router_tuned_cfg_supported(replace(a4w4, block_m=16), True)


def test_router_entry_rejects_bad_inputs():
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe_router

    M, E, topk = 16, 320, 8
    h = torch.randn(M, COLS, dtype=dtypes.bf16)
    g = torch.randn(M, E, dtype=dtypes.bf16)
    b = torch.randn(E, dtype=dtypes.bf16)
    w1 = torch.empty(E, 512, COLS // 2, dtype=dtypes.fp4x2)
    w2 = torch.empty(E, COLS, 128, dtype=dtypes.fp4x2)
    call = lambda gg, bb: fused_moe_router(
        h,
        gg,
        bb,
        w1,
        w2,
        topk,
        quant_type=QuantType.per_1x32.value,
        activation=ActivationType.Silu.value,
    )
    with pytest.raises(AssertionError, match="tokens"):
        call(g[: M - 1], b)
    with pytest.raises(AssertionError, match="correction_bias"):
        call(g, None)


# ---------------------------------------------------------------------------
# Path-pinned tests. The host picks fused vs split by token count, so these
# force both: they share device code and differ only in where the barrier is.
# ---------------------------------------------------------------------------


@pytest.fixture(params=[True, False], ids=["fused", "split"])
def path(request):
    _pin_path(request.param)
    yield "fused" if request.param else "split"
    _unpin_path()


# The op test's main sweep stops at num_valid. The downstream stage-1 GEMM
# launches over the whole buffer and reads an id per block before it checks
# num_valid_ids, so the tail is live: under vLLM's caching allocator that
# memory is a previous graph's activations, and a missed slot is a float bit
# pattern used as a token index. unit_size moves where the boundary lands
# relative to the grid stride; M moves how much tail there is.
@pytest.mark.parametrize("unit_size", [16, 32, 128])
@pytest.mark.parametrize("M", [1, 7, 23, 33, 64, 103, 128])
def test_tail_fill_exact(path, M, unit_size):
    _, (_g, _b, _h, _ref, got, _m) = _run_case(
        M, 320, 8, unit_size, dtypes.bf16, True, 1.0, None, False
    )
    fails = _tail_errs(got, M, 8, unit_size, f"{path} M={M} u={unit_size}")
    assert not fails, fails


@_regression("router_buffers")
def test_router_buffers_match_stock(case):
    fails = check_router_buffers(**case)
    assert not fails, fails


# An all-zero mask makes num_valid 0 and every phase-3 slice empty; an all-ones
# mask makes the unit table maximal. Both are reachable under EP, and both are
# where an off-by-one in the local-id scan shows up rather than in the balanced
# shard test_tokens_and_ep covers.
def _extreme_masks(E):
    m = {
        "none_owned": torch.zeros(E, dtype=torch.int32),
        "all_owned": torch.ones(E, dtype=torch.int32),
    }
    for name, sl in (
        ("one_owned", slice(E // 2, E // 2 + 1)),
        ("alternating", slice(None, None, 2)),
        ("last_only", slice(E - 1, E)),
        ("first_only", slice(0, 1)),
    ):
        t = torch.zeros(E, dtype=torch.int32)
        t[sl] = 1
        m[name] = t
    # vLLM's real buffer is E+1 with an always-masked sentinel slot.
    sent = torch.zeros(E + 1, dtype=torch.int32)
    sent[: E // 4] = 1
    m["vllm_sentinel"] = sent
    return m


@pytest.mark.parametrize("mask_name", list(_extreme_masks(320)))
@pytest.mark.parametrize("M", [1, 33, 128])
def test_ep_mask_extremes(path, M, mask_name):
    E, topk, unit_size = 320, 8, 16
    mask = _extreme_masks(E)[mask_name]
    g, b, h = _inputs(M, E, dtypes.bf16, M)
    ref = _run_stock(g, b, h, M, E, topk, unit_size, True, 1.0, mask)
    got = _alloc_poisoned(ref, M, topk, M)
    _call_fused(g, b, h, got, E, topk, unit_size, True, 1.0, mask, None)
    torch.cuda.synchronize()
    ctx = f"{path} {mask_name} M={M}"
    _assert_ok(_compare(ref, got, M, topk, unit_size), ctx)
    assert not _tail_errs(got, M, topk, unit_size, ctx)


def _numerics_inputs(M, E):
    """Inputs on the quantiser's decision boundaries, not sampled from randn.

    All-zero hidden rows drive the e8m0 abs-max reduction to its zero case, and
    huge/tiny magnitudes drive it to the exponent clamps -- the places a scale
    byte is computed rather than copied.
    """
    torch.manual_seed(0)
    hn = torch.randn(M, COLS, dtype=dtypes.bf16)
    gr = torch.randn(M, E, dtype=dtypes.bf16)
    gz = torch.zeros(M, E, dtype=dtypes.bf16)
    bd = _tie_free_bias(E)

    # Every token routes to the same experts: one expert's count is M, the rest
    # are empty. Maximal skew for the phase-2 histogram.
    gs = torch.zeros(M, E, dtype=dtypes.bf16)
    gs[:, :8] = 10.0
    # One zero row among live rows: the zero-scale case must not contaminate
    # its neighbours in the swizzled scale tile.
    hm = torch.randn(M, COLS, dtype=dtypes.bf16)
    hm[::2] = 0
    # Per-group magnitude swing: adjacent groups land on far apart exponents,
    # which is what the shuffle has to keep straight.
    hg = torch.randn(M, COLS, dtype=dtypes.bf16) * (
        2.0
        ** torch.randint(-30, 30, (1, COLS // GROUP_SIZE))
        .repeat_interleave(GROUP_SIZE, 1)
        .to(dtypes.bf16)
    )
    # One group huge: the abs-max must not leak across the group boundary.
    hs = torch.randn(M, COLS, dtype=dtypes.bf16)
    hs[:, GROUP_SIZE : 2 * GROUP_SIZE] = 50000.0
    return {
        "gating_single_hot": (gs, bd, hn),
        # Gating carries no information, so selection is decided entirely by
        # the bias -- the value the fp32/bf16 dispatch reads differently.
        "bias_decides": (gz, bd, hn),
        "bias_fp32": (gz, bd.to(torch.float32), hn),
        "hidden_zero": (gr, bd, torch.zeros(M, COLS, dtype=dtypes.bf16)),
        "hidden_half_zero": (gr, bd, hm),
        "hidden_huge": (gr, bd, torch.full((M, COLS), 60000.0, dtype=dtypes.bf16)),
        "hidden_tiny": (gr, bd, torch.full((M, COLS), 1e-38, dtype=dtypes.bf16)),
        "hidden_group_swing": (gr, bd, hg),
        "hidden_one_group_huge": (gr, bd, hs),
    }


@pytest.mark.parametrize("case", list(_numerics_inputs(1, 320)))
def test_adversarial_numerics(path, case):
    M, E, topk, unit_size = 64, 320, 8, 16
    g, b, h = _numerics_inputs(M, E)[case]
    ref = _run_stock(g, b, h, M, E, topk, unit_size, True, 1.0, None)
    got = _alloc_poisoned(ref, M, topk, 3)
    _call_fused(g, b, h, got, E, topk, unit_size, True, 1.0, None, None)
    torch.cuda.synchronize()
    _assert_ok(_compare(ref, got, M, topk, unit_size), f"{path} {case}")


def _tie_gatings(M, E, topk):
    # Exactly topk+1 experts tie for topk slots.
    gb = torch.full((M, E), -10.0, dtype=dtypes.bf16)
    gb[:, : topk + 1] = 3.0
    torch.manual_seed(0)
    return {
        # Every expert scores identically: maximal ambiguity.
        "all_equal": torch.zeros(M, E, dtype=dtypes.bf16),
        "all_ones": torch.ones(M, E, dtype=dtypes.bf16),
        "boundary_tie": gb,
        "randn": torch.randn(M, E, dtype=dtypes.bf16),
    }


# Deliberate top-k ties: which expert wins is a free choice and the two paths
# may differ. What is NOT free is the multiset of weights per token, the total
# routed row count, and the tail -- a tie must not drop or duplicate a row.
@pytest.mark.parametrize("case", ["all_equal", "all_ones", "boundary_tie", "randn"])
def test_gating_ties(path, case):
    M, E, topk, unit_size = 64, 320, 8, 16
    g = _tie_gatings(M, E, topk)[case]
    b = torch.zeros(E, dtype=dtypes.bf16)
    torch.manual_seed(0)
    h = torch.randn(M, COLS, dtype=dtypes.bf16)
    ref = _run_stock(g, b, h, M, E, topk, unit_size, True, 1.0, None)
    got = _alloc_poisoned(ref, M, topk, 5)
    _call_fused(g, b, h, got, E, topk, unit_size, True, 1.0, None, None)
    torch.cuda.synchronize()

    ctx = f"{path} {case}"
    nv = int(got["nv"][0])
    # num_valid itself is NOT invariant under ties: a different winning expert
    # changes that expert's row count and so how much its last unit is padded.
    # What is invariant is the number of REAL rows -- every (token, slot) pair
    # routes somewhere exactly once.
    sentinel = (M & 0xFFFFFF) | ((topk & 0xFF) << 24)
    live = got["sids"][:nv][got["sids"][:nv] != sentinel]
    assert live.numel() == M * topk, f"{ctx}: {live.numel()} real rows, nv={nv}"
    assert len(set(live.tolist())) == live.numel(), f"{ctx}: duplicate routed rows"

    rw = torch.sort(ref["tw"], dim=1).values
    gw = torch.sort(got["tw"], dim=1).values
    d = float((rw - gw).abs().max())
    assert d <= W_TOL, f"{ctx}: per-token weight multiset differs by {d:.2e}"

    ti = got["ti"]
    assert not int(((ti < 0) | (ti >= E)).sum()), f"{ctx}: topk_ids out of range"
    dup = [r for r in range(M) if len(set(ti[r].tolist())) != topk]
    assert not dup, f"{ctx}: tokens {dup[:4]} elected a duplicate expert"
    assert not _tail_errs(got, M, topk, unit_size, ctx)


# num_valid landing exactly on max_tokens leaves no tail to fill; valid_blocks
# landing exactly on gridDim leaves the last phase-3 slice empty. M spans every
# grid inflection: the GRID floor (16), num_cu, and the split crossover (104).
@pytest.mark.parametrize("unit_size,topk", [(16, 8), (128, 8), (16, 1), (64, 2)])
@pytest.mark.parametrize(
    "M", [1, 2, 15, 16, 17, 63, 65, 102, 104, 105, 127, 129, 160, 200, 255, 256]
)
def test_shape_boundaries(path, M, unit_size, topk):
    E = 320
    g, b, h = _inputs(M, E, dtypes.bf16, M)
    ref = _run_stock(g, b, h, M, E, topk, unit_size, True, 1.0, None)
    got = _alloc_poisoned(ref, M, topk, M)
    try:
        _call_fused(g, b, h, got, E, topk, unit_size, True, 1.0, None, None)
        torch.cuda.synchronize()
    except RuntimeError as exc:
        # The LDS budget check is a documented refusal, not a failure.
        if "shared memory" in str(exc) or "resident" in str(exc):
            pytest.skip(str(exc))
        raise
    ctx = f"{path} M={M} u={unit_size} topk={topk}"
    _assert_ok(_compare(ref, got, M, topk, unit_size), ctx)
    assert not _tail_errs(got, M, topk, unit_size, ctx)


# The two launch paths share device code and differ only in where the barrier
# is, so any divergence localises the bug to the barrier, not to the routing.
@pytest.mark.parametrize("M", [1, 16, 33, 64, 100, 103, 104, 128, 200])
def test_fused_split_agree(M):
    E, topk, unit_size = 320, 8, 16
    g, b, h = _inputs(M, E, dtypes.bf16, M)
    ref = _run_stock(g, b, h, M, E, topk, unit_size, True, 1.0, None)
    keys = ("ti", "tw", "sids", "sw", "seids", "nv", "o4", "osc")
    outs = {}
    try:
        for fused in (True, False):
            _pin_path(fused)
            got = _alloc_poisoned(ref, M, topk, M)
            _call_fused(g, b, h, got, E, topk, unit_size, True, 1.0, None, None)
            torch.cuda.synchronize()
            outs[fused] = {k: got[k].clone() for k in keys}
    finally:
        _unpin_path()
    diff = {
        k: int((outs[True][k] != outs[False][k]).sum())
        for k in keys
        if not torch.equal(outs[True][k], outs[False][k])
    }
    assert not diff, f"M={M}: fused and split differ in {diff}"


@_regression("zero_renorm_sum")
def test_zero_renorm_sum_matches_stock(case):
    fails = check_zero_renorm_sum(**case)
    assert not fails, fails


def test_checker_rejects_nonfinite_weights():
    fails = check_nonfinite_rejected()
    assert not fails, fails


def test_graph_replay_survives_workspace_growth():
    fails = check_graph_replay_growth()
    assert not fails, fails


# ---------------------------------------------------------------------------
# Fused shared experts (checks and cases live with REGRESSIONS above).
# ---------------------------------------------------------------------------


@_regression("shared")
def test_shared(case):
    fails = check_shared(**case)
    assert not fails, fails


@_regression("shared_weight_untouched")
def test_shared_weight_untouched_by_renorm(case):
    fails = check_shared_weight_untouched(**case)
    assert not fails, fails


@_regression("shared_no_double_count")
def test_shared_no_double_count(case):
    fails = check_shared_no_double_count(**case)
    assert not fails, fails


@_regression("nshared_zero_unchanged")
def test_nshared_zero_unchanged(case):
    fails = check_nshared_zero_unchanged(**case)
    assert not fails, fails


@_regression("shared_tail_fill")
def test_shared_tail_fill_exact(case):
    fails = check_shared_tail_fill(**case)
    assert not fails, fails


# Phase 1 places the shared rows on the lanes just past topk, inside the one
# wave the selection runs in, so topk + n_shared must fit in 64.
@pytest.mark.parametrize("topk,n_shared,ok", [(63, 1, True), (64, 1, False)])
def test_shared_topk_total_boundary(topk, n_shared, ok):
    M, E, unit_size = 8, 320, 16
    g, b, h = _inputs(M, E, dtypes.bf16, 0)
    ref = _run_stock(
        g, b, h, M, E, topk, unit_size, True, 1.0, None, n_shared, 1.0, 0, 1
    )
    got = _alloc(ref, M, topk + n_shared)
    call = lambda: _call_fused(
        g, b, h, got, E, topk, unit_size, True, 1.0, None, None, n_shared, 1.0, 0, 1
    )
    if ok:
        call()
        torch.cuda.synchronize()
        _assert_ok(_compare(ref, got, M, topk + n_shared, unit_size), f"topk={topk}")
    else:
        with pytest.raises(RuntimeError):
            call()


# The 512 cap is on routed experts alone. The pair scan reaches 2*BlockSize
# slots; the fused shared tail past that is filled serially, so a full
# 512-expert model runs with shared experts fused, under EP too.
@pytest.mark.parametrize(
    "E,n_shared,ep,ok",
    [
        (512, 0, None, True),
        (512, 0, (0, 4, False), True),
        (511, 1, None, True),
        (512, 1, None, True),
        (512, 1, (0, 4, False), True),
        (513, 0, None, False),
        (513, 1, None, False),
    ],
)
def test_expert_slot_cap(E, n_shared, ep, ok):
    M, topk, unit_size = 8, 8, 16
    ep_rank, ep_size = (0, 1) if ep is None else (ep[0], ep[1])
    mask = None if ep is None else _make_mask(E, ep_rank, ep_size, n_shared=n_shared)
    g, b, h = _inputs(M, E, dtypes.bf16, 0)
    shared = {
        "n_shared": n_shared,
        "shared_w": 1.0,
        "ep_rank": ep_rank,
        "ep_size": ep_size,
    }
    if not ok:
        ref = _run_stock(g, b, h, M, 320, topk, unit_size, True, 1.0, None)
        got = _alloc(ref, M, topk + n_shared)
        with pytest.raises(RuntimeError):
            _call_fused(
                g, b, h, got, E, topk, unit_size, True, 1.0, mask, None, **shared
            )
        return
    ref = _run_stock(g, b, h, M, E, topk, unit_size, True, 1.0, mask, **shared)
    got = _alloc(ref, M, topk + n_shared)
    _call_fused(g, b, h, got, E, topk, unit_size, True, 1.0, mask, None, **shared)
    torch.cuda.synchronize()
    _assert_ok(_compare(ref, got, M, topk + n_shared, unit_size), f"E={E}")


def test_shared_bad_args_rejected():
    """Configurations the entry cannot serve must be refused, not mis-routed."""
    M, E, topk, unit_size, n_shared = 16, 320, 8, 16, 1
    g, b, h = _inputs(M, E, dtypes.bf16, 0)
    mask = _make_mask(E, 0, 4, n_shared=n_shared)
    ref = _run_stock(
        g, b, h, M, E, topk, unit_size, True, 1.0, mask, n_shared, 1.0, 0, 4
    )
    got = _alloc(ref, M, topk + n_shared)

    def call(**kw):
        kw = {"n_shared": n_shared, "shared_w": 1.0, "ep_rank": 0, "ep_size": 4, **kw}
        a = kw.pop("outs", got)
        m = kw.pop("mask", mask)
        _call_fused(g, b, h, a, E, topk, unit_size, True, 1.0, m, None, **kw)

    # More shared experts than the kernel instantiates.
    with pytest.raises(RuntimeError):
        call(n_shared=2)
    # A rank index outside the world it is round-robining over.
    with pytest.raises(RuntimeError):
        call(ep_rank=4)
    with pytest.raises(RuntimeError):
        call(ep_rank=-1)
    # ep_size > 1 with no mask has no sentinel slot for a non-owner to park on.
    with pytest.raises(RuntimeError):
        call(mask=None)
    # A mask sized for the routed experts alone leaves the shared slots and the
    # sentinel unmapped.
    with pytest.raises(RuntimeError):
        call(mask=torch.ones(E, dtype=torch.int32))
    with pytest.raises(RuntimeError):
        call(mask=torch.ones(E + n_shared, dtype=torch.int32))
    # topk_ids/topk_weights sized [M, topk] would have every token past the
    # first write past its row.
    narrow = dict(got)
    narrow["ti"] = torch.full((M, topk), -1, dtype=torch.int32)
    narrow["tw"] = torch.zeros(M, topk, dtype=dtypes.fp32)
    with pytest.raises(RuntimeError):
        call(outs=narrow)


def test_config_supported_scalar_gate():
    """Limits knowable without tensors must decline at `config_supported`.

    Backend selection calls it once; anything only `fused_moe_router_supported`
    catches is re-checked every forward.
    """
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe_router_config_supported
    from aiter.ops.flydsl.moe.moe_common import GateMode

    ask = lambda **kw: fused_moe_router_config_supported(
        **{
            "hidden_dim": COLS,
            "hidden_dtype": dtypes.bf16,
            "w1_dtype": dtypes.fp4x2,
            "quant_type": QuantType.per_1x32.value,
            "activation": ActivationType.Silu.value,
            "gate_mode": GateMode.SEPARATED.value,
            **kw,
        }
    )
    assert ask()
    assert ask(num_fused_shared_experts=1)
    # One wave of lanes past topk: a second shared row has nowhere to go, and
    # the entry TORCH_CHECKs rather than declining.
    assert not ask(num_fused_shared_experts=2)
    assert not ask(num_fused_shared_experts=-1)
    assert not ask(hidden_dim=2048)
    assert not ask(hidden_dtype=dtypes.fp16)
    assert not ask(activation=ActivationType.Gelu.value)
    assert not ask(gate_mode=GateMode.INTERLEAVE.value)


def test_global_num_experts_derivations():
    """The three ways `fused_moe_router_supported` learns the gating width.

    All must land on what `fused_moe_router` reads off gating_output, or the
    `topk <= global_E` and cap checks guard the wrong quantity. Sized so only
    global_E can trip them.
    """
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import FUSED_MOE_ROUTER_MAX_EXPERTS
    from aiter.fused_moe import fused_moe_router_supported as ask

    M, E, topk, n_shared = 16, 320, 8, 1
    h = torch.randn(M, COLS, dtype=dtypes.bf16)
    base = {
        "quant_type": QuantType.per_1x32.value,
        "activation": ActivationType.Silu.value,
    }

    def w(local_E):
        return (
            torch.empty(local_E, 512, COLS // 2, dtype=dtypes.fp4x2),
            torch.empty(local_E, COLS, 128, dtype=dtypes.fp4x2),
        )

    # Explicit: taken as given, whatever the shapes imply.
    w1, w2 = w(E)
    assert ask(h, w1, w2, topk, global_num_experts=E, **base)
    assert not ask(h, w1, w2, topk, global_num_experts=topk - 1, **base)
    assert not ask(
        h, w1, w2, topk, global_num_experts=FUSED_MOE_ROUTER_MAX_EXPERTS + 1, **base
    )

    # From the mask: spans routed + shared + sentinel, so both come off.
    over = FUSED_MOE_ROUTER_MAX_EXPERTS + 1
    w1, w2 = w(E // 4 + n_shared)
    assert ask(
        h,
        w1,
        w2,
        topk,
        expert_mask=_make_mask(E, 0, 4, n_shared=n_shared),
        num_fused_shared_experts=n_shared,
        **base,
    )
    assert not ask(
        h,
        w1,
        w2,
        topk,
        expert_mask=_make_mask(over, 0, 4, n_shared=n_shared),
        num_fused_shared_experts=n_shared,
        **base,
    )

    # No mask: no EP, so w1 holds routed plus shared.
    w1, w2 = w(E + n_shared)
    assert ask(h, w1, w2, topk, num_fused_shared_experts=n_shared, **base)
    w1, w2 = w(topk - 1 + n_shared)
    assert not ask(h, w1, w2, topk, num_fused_shared_experts=n_shared, **base)


def test_shared_supported_gate():
    """`fused_moe_router_supported` must agree with the entry's limits."""
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe_router_supported

    M, E, topk = 16, 320, 8
    h = torch.randn(M, COLS, dtype=dtypes.bf16)
    w1 = torch.empty(E, 512, COLS // 2, dtype=dtypes.fp4x2)
    w2 = torch.empty(E, COLS, 128, dtype=dtypes.fp4x2)
    ask = lambda tk, ns, **kw: fused_moe_router_supported(
        h,
        w1,
        w2,
        tk,
        quant_type=QuantType.per_1x32.value,
        activation=ActivationType.Silu.value,
        num_fused_shared_experts=ns,
        **kw,
    )
    assert ask(topk, 0)
    assert ask(topk, 1)
    assert not ask(topk, 2)
    assert not ask(64, 1)
    assert not ask(0, 0)
    assert not ask(topk, 0, doweight_stage1=True)
    assert not ask(topk, 0, swiglu_limit=7.0)
    assert ask(topk, 0, swiglu_limit=0)
    assert ask(topk, 0, swiglu_limit=float("inf"))


@pytest.mark.parametrize("n_shared", [0, 1])
@pytest.mark.parametrize("ep", [False, True])
def test_cfg_topk_matches_stock(ep, n_shared):
    """The tuned-config key must be the one the unfused path would build.

    Stock passes `topk_ids.shape[1]` to the lookup unchanged, and the caller
    widens it by the shared slots and, under EP + shared fusion, one sentinel
    slot. This path builds `topk_ids` itself, so `_cfg_topk` has to rebuild
    that width.
    """
    from aiter.fused_moe import _cfg_topk

    topk = 8
    mask = torch.empty(1, dtype=dtypes.i32) if ep else None
    # What vLLM allocates for the stock path (init_aiter_topK_meta_data).
    stock_width = topk + n_shared + (1 if (ep and n_shared) else 0)
    assert _cfg_topk(topk, n_shared, mask) == stock_width


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-m",
        type=str2tuple,
        default=[1, 8, 23, 32, 33, 64, 100, 103, 104, 105, 128],
        help="""Token counts. 103/104/105 straddle the fused/split crossover.
    e.g.: -m 1,64,128""",
    )
    parser.add_argument(
        "-ek",
        "--expert_topk",
        type=str2tuple,
        nargs="*",
        default=[[256, 1], [256, 2], [320, 8], [512, 8]],
        help="""Expert count and topk pairs.
    e.g.: -ek 320,8""",
    )
    parser.add_argument(
        "-u",
        "--unit_size",
        type=str2tuple,
        default=[16, 32, 64, 128],
        help="""Sort block sizes (block_size_M), powers of two.
    e.g.: -u 16,32""",
    )
    parser.add_argument(
        "-s",
        "--stress_iters",
        type=int,
        default=128,
        help="""Back-to-back launches in the grid-barrier stress test.
    e.g.: -s 512""",
    )
    args = parser.parse_args()
    # str2tuple collapses a comma-less argument to a bare int.
    as_list = lambda v: list(v) if isinstance(v, (list, tuple)) else [v]
    args.m = as_list(args.m)
    args.unit_size = as_list(args.unit_size)
    args.expert_topk = [tuple(as_list(x)) for x in args.expert_topk]

    if not SUPPORTED:
        print(f"skip test_fused_moe_router: {_skip_msg()}")
        sys.exit(0)

    base_E, base_topk, base_u = 320, 8, 16
    sections = {}

    # Tokens x EP placement, at the base config.
    df = [
        bench_fused_moe_router(
            m, base_E, base_topk, base_u, dtypes.bf16, True, 1.0, ep, False
        )
        for ep, m in itertools.product(["noEP", "EP_r0", "EP_r2", "EP_vllm"], args.m)
    ]
    sections["tokens_ep"] = pd.DataFrame(df)

    # One axis at a time off the base config: the full product is far more
    # configs than the shard budget allows and adds little coverage.
    probe_m = [m for m in (1, 64, 128) if m in args.m] or args.m[:1]
    df = [
        bench_fused_moe_router(
            m, base_E, base_topk, u, dtypes.bf16, True, 1.0, "noEP", False
        )
        for u, m in itertools.product(args.unit_size, probe_m)
    ]
    sections["unit_size"] = pd.DataFrame(df)

    df = [
        bench_fused_moe_router(
            m, E, topk, base_u, dtypes.bf16, True, 1.0, "noEP", False
        )
        for (E, topk), m in itertools.product(args.expert_topk, probe_m)
    ]
    sections["experts_topk"] = pd.DataFrame(df)

    df = [
        bench_fused_moe_router(
            64, base_E, base_topk, base_u, bias_dtype, renorm, rsf, "noEP", moe_buf
        )
        for bias_dtype, renorm, rsf, moe_buf in [
            (dtypes.bf16, True, 1.0, True),
            (dtypes.fp32, True, 1.0, False),
            (dtypes.bf16, False, 1.0, False),
            (dtypes.bf16, True, 2.5, False),
        ]
    ]
    sections["options"] = pd.DataFrame(df)

    # Fixed inputs the sweep cannot produce: degenerate numerics, the public
    # buffer sizing, CUDA-graph replay and fused shared experts. Same checks
    # and cases as the pytest wrappers, independent of -m/-u/-ek.
    sections["regressions"] = pd.DataFrame(
        [
            bench_regression(name, case)
            for name, (_check, cases) in REGRESSIONS.items()
            for case in cases
        ]
    )

    failed = []
    for name, frame in sections.items():
        aiter.logger.info(
            "fused_moe_router %s summary (markdown):\n%s",
            name,
            frame.to_markdown(index=False),
        )
        err_cols = [c for c in frame.columns if c.endswith("_err")]
        bad = frame[
            frame[err_cols]
            .apply(lambda c: c.abs() > (W_TOL if c.name.endswith("_w_err") else 0))
            .any(axis=1)
        ]
        if len(bad):
            print(f"\nERROR: {len(bad)} failing config(s) in {name}:")
            print(bad.to_string(index=False))
            failed.append(name)

    stress = bench_barrier_stress(
        [1, 33, 64, 100, 128], base_E, base_topk, base_u, args.stress_iters
    )
    aiter.logger.info(
        "fused_moe_router barrier stress: %d launches, %d bad",
        stress["launches"],
        stress["stress_err"],
    )
    if stress["stress_err"]:
        failed.append("barrier_stress")

    if check_rejects_bad_shapes():
        failed.append("bad_shapes")

    if failed:
        print(
            f"FAIL: section(s) with regressions: {', '.join(failed)}", file=sys.stderr
        )
        sys.exit(1)
    print("All fused_moe_router tests passed!")


if __name__ == "__main__":
    main()
