# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Regression + perf sweep for the opus fp8 e8m0 mxscale flatmm split-K BMM.

Covers the mmajor DeepSeek-V4 wo_a path: O/Y are [M, G, *] (transposed views of
batch-major [G, M, *]); wo_a + w_scale stay batch-major. Activation scale is
per-token e8m0 (GROUP_M=1), weight scale is 128x128-block e8m0. Candidates are
kid 0 (always-runnable baseline) and the public dispatch path; the reference is
a dequantized fp32 einsum. Per-kid perf comparison / winner selection lives in
``csrc/opus_gemm/opus_bmm_mxscale_tune.py``.

``--check-m-align`` runs a different check instead of the sweep: an every-kid
guard that OpusGemmInstance.m_align still matches launcher behaviour (see
``check_m_align``). It is kept out of the sweep because it deliberately provokes
launch failures and needs no timing.

Usage:
    python3 op_tests/test_opus_a8w8_bmm.py
    python3 op_tests/test_opus_a8w8_bmm.py -s 512,1024,4096 -g 2 -d bf16
    python3 op_tests/test_opus_a8w8_bmm.py --check-m-align
"""

import argparse
import itertools
import sys

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.opus import opus_bmm
from aiter.ops.opus.gemm_op_a8w8 import (
    _opus_gemm_a8w8_mxscale_bmm_launch_raw,
)
from aiter.ops.opus.policy import lookup_mxscale_bmm_config
from aiter.ops.shuffle import shuffle_weight
from aiter.test_common import benchmark, checkAllclose, run_perftest
from csrc.opus_gemm.opus_gemm_common import (
    a8w8_mxscale_bmm_kernels_list,
)

SUPPORTED_GFX = ["gfx950"]  # fp8 e8m0 mxscale flatmm is gfx950-only
# Default quantisation block. GROUP_M is always 1 (per token); GROUP_N and
# GROUP_K move together, since A and B quantise on the same block -- DSv4's 128
# or MX's 32. The helpers below take it as an argument so one shape can be
# generated at either granularity and handed to the kid tuned for it.
GROUP = 128
_DT = {"fp32": dtypes.fp32, "bf16": dtypes.bf16}


def _run_opus(
    x,
    weight,
    out,
    x_scale,
    w_scale,
    kid,
    split_k=1,
    workspace=None,
):
    opus_bmm(
        x.transpose(0, 1),
        weight,
        out.transpose(0, 1),
        family="a8w8_mxscale_bmm",
        kid=int(kid),
        layout="mxscale_bmm",
        x_scale=x_scale.transpose(0, 1),
        w_scale=w_scale,
        split_k=int(split_k),
        workspace=workspace,
    )
    return out


def _preshuffled_kids():
    """Kids whose B must be shuffle_weight(w, layout=(16, 16)).

    Imported lazily for the same reason as _align_kids: the helpers here are
    reused by scripts that must not need the codegen package on sys.path.
    """
    from csrc.opus_gemm.opus_gemm_common import a8w8_mxscale_bmm_kernel_lists

    return {
        int(kid)
        for fam in a8w8_mxscale_bmm_kernel_lists
        for kid, inst in fam.items()
        if inst.needs_preshuffled_b
    }


def _scale_picker(xs_mx, ws_mx, n, k):
    """Return kid -> the (A, B) scale buffers that kid reads.

    Every built kid reads ordinary per-token / per-block scales; only A is
    flipped token-major to match the launcher. Kept as a picker so a kid that
    wants a different scale layout has one place to say so.
    """
    scales = (xs_mx.transpose(0, 1), ws_mx)

    def pick(kid):
        return scales

    return pick


def _weight_picker(W_mx):
    """Return kid -> the B buffer that kid reads, shuffling at most once.

    A preshuffled kid handed the row-major buffer does not raise, it just
    computes the wrong answer against the same reference, so the choice cannot
    be left to the caller.
    """
    preshuffled = _preshuffled_kids()
    cache = {}

    def pick(kid):
        if kid not in preshuffled:
            return W_mx
        if "sh" not in cache:
            cache["sh"] = shuffle_weight(W_mx, layout=(16, 16))
        return cache["sh"]

    return pick


def _to_e8m0_scale(scale):
    # Round scale up to a power of two so quantized fp8 values stay in range.
    e = torch.ceil(torch.log2(scale.to(dtypes.fp32))).to(torch.int32) + 127
    e = torch.clamp(e, 0, 255).to(torch.uint8)
    scale_pow2 = torch.exp2(e.to(dtypes.fp32) - 127.0)
    return e, scale_pow2


def _quant_per_token_e8m0(x_bf16, group=GROUP):
    """[G,M,K] bf16 -> fp8 + e8m0 x_scale [G,M,K/group] + fp32 scale."""
    G, M, K = x_bf16.shape
    xb = x_bf16.to(dtypes.fp32).view(G, M, K // group, group)
    raw = xb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 448.0
    e8m0, scale = _to_e8m0_scale(raw)
    q = (xb / scale).clamp(-448.0, 448.0).to(dtypes.fp8)
    return q.view(G, M, K), e8m0.squeeze(-1), scale.squeeze(-1)


def _quant_block_e8m0(w_bf16, group=GROUP, group_n=None):
    """[G,N,K] bf16 -> fp8 + e8m0 w_scale [G,N/group,K/group] + fp32 scale."""
    G, N, K = w_bf16.shape
    group_n = group if group_n is None else group_n
    wb = w_bf16.to(dtypes.fp32).view(G, N // group_n, group_n, K // group, group)
    raw = wb.abs().amax(dim=(2, 4), keepdim=True).clamp(min=1e-8) / 448.0
    e8m0, scale = _to_e8m0_scale(raw)
    q = (wb / scale).clamp(-448.0, 448.0).to(dtypes.fp8)
    return (
        q.view(G, N, K),
        e8m0.view(G, N // group_n, K // group),
        scale.view(G, N // group_n, K // group),
    )


def run_torch(O_fp8, W_fp8, x_scale, w_scale, group=GROUP, group_n=None):
    """Reference: dequant fp8 -> fp32 einsum -> [G,M,N]. Not timed."""
    G, M, K = O_fp8.shape
    N = W_fp8.shape[1]
    group_n = group if group_n is None else group_n
    act = O_fp8.to(dtypes.fp32).view(G, M, K // group, group)
    act = (act * x_scale.unsqueeze(-1)).view(G, M, K)
    W = W_fp8.to(dtypes.fp32).view(G, N // group_n, group_n, K // group, group)
    W = (W * w_scale.view(G, N // group_n, 1, K // group, 1)).view(G, N, K)
    return torch.einsum("gmk,gnk->gmn", act, W).to(dtypes.fp32)


def _block_varied(shape, k):
    """Signed random tensor whose per-128-K-block magnitude spans several powers
    of two, so the e8m0 128-block scales cover many exponents.

    ``rand()/10`` (non-negative, near-uniform) is what let the shipped
    local kids 64/65
    tileN COM_REP_N>1 kernels pass this test at ~0.007 rel while silently
    transposing output column groups: a pure column permutation over symmetric
    positive columns barely moves any element, and the collapsed single block
    scale hides scale-application bugs. Signed data makes swapped columns
    uncorrelated (~100% element mismatch), and the varied amplitude exercises
    real per-block scales -- together they turn this test into a real guard."""
    x = torch.randn(shape, dtype=dtypes.fp32)
    amp = torch.exp2(torch.randint(-4, 4, (k // GROUP,), device=x.device).float())
    x = x * amp.repeat_interleave(GROUP)
    return x.to(dtypes.bf16)


@benchmark()
def test_mxscale_bmm(g, m, n, k, dtype):
    ydt = _DT[dtype]
    # Canonical batch-major tensors, then feed the kernel transposed (mmajor)
    # views exactly like the DSV4 wo_a call does (zero-copy, no contiguous copy).
    O_bf16 = _block_varied((g, m, k), k)
    W_bf16 = _block_varied((g, n, k), k)
    O_mx, xs_mx, xs_fp32 = _quant_per_token_e8m0(O_bf16)
    W_mx, ws_mx, ws_fp32 = _quant_block_e8m0(W_bf16)

    O_in = O_mx.transpose(0, 1)  # [m,g,k] view
    xs_in = xs_mx.transpose(0, 1)  # [m,g,k/128] view
    ref = run_torch(O_mx, W_mx, xs_fp32, ws_fp32).transpose(0, 1)  # [m,g,n]
    y_shape = (m, g, n)

    weight_for = _weight_picker(W_mx)

    def _call(kid):
        Y = torch.empty(y_shape, dtype=ydt)
        _opus_gemm_a8w8_mxscale_bmm_launch_raw(
            O_in,
            weight_for(kid),
            Y,
            xs_in,
            ws_mx,
            workspace=None,
            kid=kid,
            split_k=1,
        )
        return Y

    # Correctness-focused: local kid 0 is a fixed baseline with no
    # tile-alignment requirement (always runnable), plus the public dispatch path
    # end to end. Per-kid perf comparison / winner selection lives in
    # csrc/opus_gemm/opus_bmm_mxscale_tune.py, not here.
    candidates = {"kid0_k32_fused": (lambda: _call(0), ref)}

    # Public backend-neutral entry: per-(g,m,n,k) tuned-CSV lookup + heuristic
    # final-kid resolution + libtype backend routing. Split-one uses the
    # checked raw fast path; a future split-K tuned row uses public opus_bmm.
    candidates["auto (batched_gemm_a8w8_mxscale)"] = (
        lambda: aiter.batched_gemm_a8w8_mxscale(O_in, W_mx, xs_in, ws_mx, dtype=ydt),
        ref,
    )

    flops = 2.0 * g * m * n * k
    # fp8 A + fp8 W + e8m0 scales (uint8) + output.
    nbytes = (
        g * m * k
        + g * n * k
        + g * m * (k // GROUP)
        + g * (n // GROUP) * (k // GROUP)
        + m * g * n * torch.empty((), dtype=ydt).element_size()
    )

    ret = {"gfx": get_gfx()}
    for name, (fn, fn_ref) in candidates.items():
        out, us = run_perftest(fn)
        err = checkAllclose(
            fn_ref.to(dtypes.fp32),
            out.to(dtypes.fp32),
            rtol=1e-2,
            atol=1e-2,
            msg=f"mxscale_bmm {name} g={g} m={m} n={n} k={k}",
        )
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


@benchmark()
def test_mxscale_bmm_batch_first(g, m, n, k, dtype):
    """Batch-leading (batch-major) round trip.

    The caller's natural DSV4 buffers are batch-major: batch is the *first*
    (outermost-in-memory) dimension -- activation/output are [G, M, *], weight
    is [G, N, K]. They are handed to the kernel as zero-copy [M, G, *]
    transposed views (dim0=M, dim1=batch), and the result is written straight
    back into a batch-major [G, M, N] buffer through its [M, G, N] view.

    This is the stride path the dropped ``_mmajor`` suffix used to over-claim:
    the batch axis sits at an arbitrary (here outermost) memory position while
    only K (inputs) and N (output) stay contiguous. Same tuned CSV / heuristic
    entries must serve it. Correctness is checked in the caller's native
    [G, M, N] order.
    """
    ydt = _DT[dtype]
    O_bf16 = _block_varied((g, m, k), k)
    W_bf16 = _block_varied((g, n, k), k)
    O_mx, xs_mx, xs_fp32 = _quant_per_token_e8m0(O_bf16)
    W_mx, ws_mx, ws_fp32 = _quant_block_e8m0(W_bf16)

    O_in = O_mx.transpose(0, 1)  # [m, g, k] view (K contiguous)
    xs_in = xs_mx.transpose(0, 1)  # [m, g, k/128] view
    ref = run_torch(O_mx, W_mx, xs_fp32, ws_fp32)  # [g, m, n] batch-major

    weight_for = _weight_picker(W_mx)

    def _call_raw(kid):
        # Batch-major output buffer; hand the kernel its [m, g, n] view so the
        # store lands at Y.stride(1) (batch) = m*n (outermost), N contiguous.
        Yb = torch.empty((g, m, n), dtype=ydt)
        _opus_gemm_a8w8_mxscale_bmm_launch_raw(
            O_in,
            weight_for(kid),
            Yb.transpose(0, 1),
            xs_in,
            ws_mx,
            workspace=None,
            kid=kid,
            split_k=1,
        )
        return Yb  # [g, m, n]

    def _call_auto():
        # Resolve the final local kid here, then use public opus_bmm with a
        # caller-owned batch-major output view.
        Yb = torch.empty((g, m, n), dtype=ydt)
        cfg = lookup_mxscale_bmm_config(g, m, n, k)
        _run_opus(
            O_in,
            W_mx,
            Yb.transpose(0, 1),
            xs_in,
            ws_mx,
            int(cfg["kernelId"]) if cfg is not None else 0,
            int(cfg["splitK"]) if cfg is not None else 1,
        )
        return Yb

    # Correctness-focused: kid 0 as the batch-major baseline,
    # plus the backend dispatch path writing into the batch-major buffer via
    # out=. Per-kid perf sweep lives in csrc/opus_gemm/opus_bmm_mxscale_tune.py.
    candidates = {"kid0_k32_fused": (lambda: _call_raw(0), ref)}
    candidates["auto (public opus_bmm)"] = (_call_auto, ref)

    flops = 2.0 * g * m * n * k
    # fp8 A + fp8 W + e8m0 scales (uint8) + output.
    nbytes = (
        g * m * k
        + g * n * k
        + g * m * (k // GROUP)
        + g * (n // GROUP) * (k // GROUP)
        + m * g * n * torch.empty((), dtype=ydt).element_size()
    )

    ret = {"gfx": get_gfx()}
    for name, (fn, fn_ref) in candidates.items():
        out, us = run_perftest(fn)
        err = checkAllclose(
            fn_ref.to(dtypes.fp32),
            out.to(dtypes.fp32),
            rtol=1e-2,
            atol=1e-2,
            msg=f"mxscale_bmm_batch_first {name} g={g} m={m} n={n} k={k}",
        )
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


# These two functions are CLI benchmarks whose required arguments come from
# ``main()`` rather than pytest fixtures.  Keep their historical names for the
# benchmark report while preventing pytest from invoking them with no shape.
test_mxscale_bmm.__test__ = False
test_mxscale_bmm_batch_first.__test__ = False


# --- tileN column-map regression guard ------------------------------------
# kid64/65 are COM_REP_N>1 kernels that previously transposed output column
# groups. Keep them out of the narrow perf table, but always exercise both
# output layouts with signed, varied-block-scale data so the bug cannot
# silently return.
#
# kid85/86/87 are here for the adjacent reason: they reach the T_M=1 / T_N=2
# grid because they asked for it (TILE_N_) rather than because B_M == 16 left
# them no choice, so they are the first to run that column map with an M axis
# spanning more than one tile. The shape is deliberately not tile-aligned (100
# rows over a 64-row tile) because an aligned one hides the M mask, which is the
# other thing a grid change can break. Plain-scale, so this checks the grid
# alone; the shuffled layout has its own guards.
_TILEN_REGRESSION_CASES = (
    # (G, M, N, K),        kids sharing that shape
    ((2, 16, 128, 1024), (64, 65)),
    ((2, 100, 128, 1024), (85, 86, 87)),
)
_TILEN_REGRESSION_ERR_TOL = 0.003


def check_tilen_column_map():
    """Check tileN-grid kids' column mapping for token- and batch-major output."""
    failures = []
    checked = 0

    for (g, m, n, k), kids in _TILEN_REGRESSION_CASES:
        O_mx, xs_mx, xs_fp32 = _quant_per_token_e8m0(_block_varied((g, m, k), k))
        W_mx, ws_mx, ws_fp32 = _quant_block_e8m0(_block_varied((g, n, k), k))
        O_in = O_mx.transpose(0, 1)
        xs_in = xs_mx.transpose(0, 1)
        ref = run_torch(O_mx, W_mx, xs_fp32, ws_fp32).transpose(0, 1)
        # Must go through the picker: kid85/86/87 are bpreshuffle kids, and a
        # preshuffled kid handed the row-major buffer does not raise, it just
        # returns a wrong answer. kid64/65 predate this and are row-major, so
        # the guard used to pass W_mx directly and was correct only by accident.
        weight_for = _weight_picker(W_mx)

        for kid in kids:
            for layout in ("token-major", "batch-major"):
                if layout == "token-major":
                    out = torch.full((m, g, n), float("nan"), dtype=dtypes.bf16)
                else:
                    out = torch.full(
                        (g, m, n), float("nan"), dtype=dtypes.bf16
                    ).transpose(0, 1)
                _opus_gemm_a8w8_mxscale_bmm_launch_raw(
                    O_in,
                    weight_for(kid),
                    out,
                    xs_in,
                    ws_mx,
                    workspace=None,
                    kid=kid,
                    split_k=1,
                )
                torch.cuda.synchronize()
                delta = (out.to(dtypes.fp32) - ref).abs()
                rows = delta.flatten(1).mean(1) / (ref.abs().flatten(1).mean(1) + 1e-9)
                err = rows.max().item()
                checked += 1
                if not (err <= _TILEN_REGRESSION_ERR_TOL):
                    failures.append(
                        f"kid {kid} g{g}/m{m}/n{n}/k{k} {layout}: "
                        f"worst row rel err {err:.4f} > {_TILEN_REGRESSION_ERR_TOL}"
                    )

    expected = sum(len(kids) for _, kids in _TILEN_REGRESSION_CASES) * 2
    assert checked == expected, f"guard ran {checked} of {expected} cases"
    assert not failures, "tileN column-map regression:\n  " + "\n  ".join(failures)
    return checked


# --- GROUP_N == GROUP_K == 32 (the MX block) ------------------------------
# These are the only kids quantised on the 32-element block, and they are the
# only thing that instantiates the per-lane scale addressing at all: every 128
# kid has SF_PER_MFMA_K == 1, so `if constexpr` discards the lane arms of
# load_sfb_lane and sf_scale_word and collapses the scale layout's lane p dim to
# extent 1. This check is therefore both the numerical guard on MX quantisation
# and the only compile coverage those arms get -- without it they are dead code
# the compiler never instantiates.
#
# Every flatmm_splitk tile that has an MX twin is checked here: they are
# generated from the 128 table, so listing a subset would leave the rest to be
# discovered broken by whoever tuned them. A twin's id is its mirror's plus
# 1000, hence 72 / 1072 for one geometry at two granularities.
#
# One shape serves all of them. N=256 is a whole number of every B_N
# (32 / 64 / 128 / 256) and K=4096 of every B_K (128 / 256 / 512). K has to be
# this large for a reason beyond divisibility: these pipelines prime several K
# tiles before the steady state and reject a launch that cannot fill the
# prefetch, so K=1024 left the B_K=256 tiles with four tiles against the six
# they want. At 4096 the deepest tiling still has eight. It is also the
# production K.
# Derived, not listed. The twins are generated from the 128 tables, so a listed
# subset goes stale the moment one is added or dropped -- a new twin would go
# unchecked until whoever tuned it found out, and the three clang cannot
# register-allocate would have to be remembered here as well as there. Reading
# the catalog makes both automatic.
#
# GROUP_N is part of the filter, not just GROUP_K: the 1x32 kids share the
# 32-element K block but scale per N row, so the square w_scale built below has
# the wrong shape for them and their launcher refuses it. Every 1x32 kid is
# preshuffled, so they are covered in the bpreshuffle file, which quantises a
# per-N-row weight for them; keeping the split on GROUP_N is what stops the two
# from drifting into each other.
_MX32_GROUP = 32
_MX32_SHAPE = (2, 128, 256, 4096)  # G, M, N, K
_MX32_ERR_TOL = 0.003
_MX32_KIDS = tuple(
    sorted(
        kid
        for kid, inst in a8w8_mxscale_bmm_kernels_list.items()
        if inst.GROUP_K == _MX32_GROUP and inst.GROUP_N == _MX32_GROUP
    )
)


def check_mx32_kids():
    """Check the GROUP_N=GROUP_K=32 kids against a 32-block reference."""
    g, m, n, k = _MX32_SHAPE
    O_mx, xs_mx, xs_fp32 = _quant_per_token_e8m0(
        _block_varied((g, m, k), k), group=_MX32_GROUP
    )
    W_mx, ws_mx, ws_fp32 = _quant_block_e8m0(
        _block_varied((g, n, k), k), group=_MX32_GROUP
    )
    O_in = O_mx.transpose(0, 1)
    ref = run_torch(O_mx, W_mx, xs_fp32, ws_fp32, group=_MX32_GROUP).transpose(0, 1)
    failures = []
    # Route B and the scales through the pickers rather than passing the
    # row-major buffers. A preshuffled kid handed row-major B does not raise, it
    # quietly computes against the same reference, so skipping the pickers turns
    # every bpreshuffle twin in this set into a silent numerical failure.
    weight_for = _weight_picker(W_mx)
    scale_for = _scale_picker(xs_mx, ws_mx, n, k)

    for kid in _MX32_KIDS:
        out = torch.full((m, g, n), float("nan"), dtype=dtypes.bf16)
        sfa, sfb = scale_for(kid)
        try:
            _run_opus(O_in, weight_for(kid), out, sfa, sfb, kid)
            torch.cuda.synchronize()
        except RuntimeError as exc:
            # A launcher refusing the shape -- too few K tiles to prime the
            # pipeline, say -- is a result about that kid, not a reason to stop
            # reporting the others.
            failures.append(f"kid {kid}: launch refused: {str(exc).strip()[-120:]}")
            continue
        delta = (out.to(dtypes.fp32) - ref).abs()
        rows = delta.flatten(1).mean(1) / (ref.abs().flatten(1).mean(1) + 1e-9)
        err = rows.max().item()
        if not (err <= _MX32_ERR_TOL):
            failures.append(f"kid {kid}: worst row rel err {err:.4f} > {_MX32_ERR_TOL}")

    assert not failures, "GROUP_K=32 kids:\n  " + "\n  ".join(failures)
    return len(_MX32_KIDS)


# --- GROUP_N == 1, GROUP_K == 32 on a row-major weight ----------------------
# Each lane reads its own column's scale row, so the weight's amplitude is also
# varied per row: with one magnitude per K block every row of a 16-column
# subtile would share a scale, and a lane reading the subtile's first row
# instead of its own would pass.
_MX1X32_KIDS = tuple(
    sorted(
        kid
        for kid, inst in a8w8_mxscale_bmm_kernels_list.items()
        if inst.GROUP_N == 1 and not inst.needs_preshuffled_b
    )
)


def check_mx1x32_kids():
    """Check the row-major GROUP_N=1, GROUP_K=32 kids against a 1x32 reference."""
    g, m, n, k = _MX32_SHAPE
    O_mx, xs_mx, xs_fp32 = _quant_per_token_e8m0(
        _block_varied((g, m, k), k), group=_MX32_GROUP
    )
    row_amp = torch.exp2(torch.randint(-4, 4, (n, 1)).float())
    W_bf16 = (_block_varied((g, n, k), k).float() * row_amp).to(dtypes.bf16)
    W_mx, ws_mx, ws_fp32 = _quant_block_e8m0(W_bf16, group=_MX32_GROUP, group_n=1)
    O_in = O_mx.transpose(0, 1)
    ref = run_torch(
        O_mx, W_mx, xs_fp32, ws_fp32, group=_MX32_GROUP, group_n=1
    ).transpose(0, 1)
    failures = []
    for kid in _MX1X32_KIDS:
        inst = a8w8_mxscale_bmm_kernels_list[kid]
        splitk_ok = (
            inst.kernel_tag == "a8w8_mxscale_bmm_flatmm_splitk" and not inst.direct_only
        )
        for split_k in (1, 2) if splitk_ok else (1,):
            out = torch.full((m, g, n), float("nan"), dtype=dtypes.bf16)
            try:
                _run_opus(O_in, W_mx, out, xs_mx.transpose(0, 1), ws_mx, kid, split_k)
                torch.cuda.synchronize()
            except RuntimeError as exc:
                failures.append(
                    f"kid {kid} sk{split_k}: launch refused: {str(exc).strip()[-120:]}"
                )
                continue
            delta = (out.to(dtypes.fp32) - ref).abs()
            rows = delta.flatten(1).mean(1) / (ref.abs().flatten(1).mean(1) + 1e-9)
            err = rows.max().item()
            if not (err <= _MX32_ERR_TOL):
                failures.append(
                    f"kid {kid} sk{split_k}: worst row rel err {err:.4f} > {_MX32_ERR_TOL}"
                )
    assert not failures, "1x32 row-major kids:\n  " + "\n  ".join(failures)
    return len(_MX1X32_KIDS)


# --- pipeline kids past the K <= 8192 scale-panel ceiling -------------------
# 12288 slides the panels a non-power-of-two number of times and ends on a
# partial window; 32768 is four times the old ceiling. The odd K-tile count
# must be refused, not computed: the main loop consumes tiles in pairs.
_LONG_K_KIDS = (154, 1154, 2154)
_LONG_K_SHAPES = ((2, 300, 512, 12288), (1, 256, 256, 32768))


def check_long_k_kids():
    """Check the sliding-panel pipeline kids at K > 8192 against a reference."""
    failures = []
    checked = 0
    for g, m, n, k in _LONG_K_SHAPES:
        for kid in _LONG_K_KIDS:
            inst = a8w8_mxscale_bmm_kernels_list[kid]
            group, group_n = inst.GROUP_K, inst.GROUP_N
            O_mx, xs_mx, xs_fp32 = _quant_per_token_e8m0(
                _block_varied((g, m, k), k), group=group
            )
            W_bf16 = _block_varied((g, n, k), k)
            if group_n == 1:
                row_amp = torch.exp2(torch.randint(-4, 4, (n, 1)).float())
                W_bf16 = (W_bf16.float() * row_amp).to(dtypes.bf16)
            W_mx, ws_mx, ws_fp32 = _quant_block_e8m0(
                W_bf16, group=group, group_n=group_n
            )
            ref = run_torch(
                O_mx, W_mx, xs_fp32, ws_fp32, group=group, group_n=group_n
            ).transpose(0, 1)
            out = torch.full((m, g, n), float("nan"), dtype=dtypes.bf16)
            _run_opus(
                O_mx.transpose(0, 1), W_mx, out, xs_mx.transpose(0, 1), ws_mx, kid
            )
            torch.cuda.synchronize()
            delta = (out.to(dtypes.fp32) - ref).abs()
            rows = delta.flatten(1).mean(1) / (ref.abs().flatten(1).mean(1) + 1e-9)
            err = rows.max().item()
            if not (err <= _MX32_ERR_TOL):
                failures.append(f"kid {kid} K={k}: worst row rel err {err:.4f}")
            checked += 1
    for kid in _LONG_K_KIDS:
        inst = a8w8_mxscale_bmm_kernels_list[kid]
        k = 12288 + 128
        O_mx, xs_mx, _ = _quant_per_token_e8m0(
            _block_varied((1, 256, k), k), group=inst.GROUP_K
        )
        W_mx, ws_mx, _ = _quant_block_e8m0(
            _block_varied((1, 256, k), k), group=inst.GROUP_K, group_n=inst.GROUP_N
        )
        out = torch.empty((256, 1, 256), dtype=dtypes.bf16)
        try:
            _run_opus(
                O_mx.transpose(0, 1), W_mx, out, xs_mx.transpose(0, 1), ws_mx, kid
            )
            torch.cuda.synchronize()
            failures.append(f"kid {kid}: accepted an odd K-tile count (K={k})")
        except RuntimeError as exc:
            if "even K" not in str(exc):
                failures.append(f"kid {kid}: K={k} refused for {str(exc)[-80:]}")
    assert not failures, "long-K pipeline kids:\n  " + "\n  ".join(failures)
    return checked


# --- compact tiles with a row-major B ---------------------------------------
# Both A layouts a tuned row has to serve: token-major, as the tuner and the
# DSV4 call hand it over, and the batch-major memory of a transposed [G, M, *]
# view with a batch-major output. M=300 leaves a tail on every tile; K=4352
# runs one full 4096 segment and a partial one.
_COMPACT_ROW_B_KIDS = tuple(
    sorted(
        kid
        for kid, inst in a8w8_mxscale_bmm_kernels_list.items()
        if inst.kernel_tag == "a8w8_mxscale_bmm_compact"
    )
)
_COMPACT_ROW_B_SHAPES = ((2, 300, 1024, 4096), (1, 64, 256, 4352))


def check_compact_row_b_kids():
    """Check the row-major compact twins against a dequantized reference."""
    assert _COMPACT_ROW_B_KIDS, "No row-major compact kernels selected for coverage"
    failures = []
    checked = 0
    for g, m, n, k in _COMPACT_ROW_B_SHAPES:
        O_mx, xs_mx, xs_fp32 = _quant_per_token_e8m0(_block_varied((g, m, k), k))
        W_mx, ws_mx, ws_fp32 = _quant_block_e8m0(_block_varied((g, n, k), k))
        ref = run_torch(O_mx, W_mx, xs_fp32, ws_fp32).transpose(0, 1)
        layouts = {
            "token-major": (
                O_mx.transpose(0, 1).contiguous(),
                xs_mx.transpose(0, 1).contiguous(),
                False,
            ),
            "batch-major": (O_mx.transpose(0, 1), xs_mx.transpose(0, 1), True),
        }
        for kid in _COMPACT_ROW_B_KIDS:
            for layout, (A, A_scale, batch_major) in layouts.items():
                if batch_major:
                    out = torch.full((g, m, n), float("nan"), dtype=dtypes.bf16)
                    out = out.transpose(0, 1)
                else:
                    out = torch.full((m, g, n), float("nan"), dtype=dtypes.bf16)
                _run_opus(A, W_mx, out, A_scale, ws_mx, kid)
                torch.cuda.synchronize()
                delta = (out.to(dtypes.fp32) - ref).abs()
                rows = delta.flatten(1).mean(1) / (ref.abs().flatten(1).mean(1) + 1e-9)
                err = rows.max().item()
                if not (err <= _MX32_ERR_TOL):
                    failures.append(
                        f"kid {kid} {(g, m, n, k)} {layout}: worst row rel err {err:.4f}"
                    )
                checked += 1
    assert not failures, "row-major compact kids:\n  " + "\n  ".join(failures)
    return checked


# --- wave1 bpreshuffle, GROUP_N == GROUP_K == 128 -------------------------
# The wave1 tiles are the only single-wave bpreshuffle pipeline in the family,
# so nothing else instantiates their B-fragment addressing. M=17 is deliberate:
# the guard is the unaligned tail, which an aligned M would let a wrong
# fragment stride pass.
_WAVE1_KIDS = (107, 108, 109, 110, 111, 112, 113, 114, 115, 116)
_WAVE1_SPLITS = (1, 2)


def check_wave1_group128():
    """Check the wave1 bpreshuffle tiles against a dequantized reference."""
    torch.manual_seed(89)
    g, m, n, k = 2, 17, 128, 1024
    x, xs, xf = _quant_per_token_e8m0(torch.randn(g, m, k))
    w, ws, wf = _quant_block_e8m0(torch.randn(g, n, k))
    xd = x.to(dtypes.fp32) * xf.repeat_interleave(GROUP, -1)
    wd = w.to(dtypes.fp32) * wf.repeat_interleave(GROUP, 1).repeat_interleave(GROUP, -1)
    ref = torch.bmm(xd, wd.transpose(1, 2)).to(dtypes.bf16)
    w_sh = shuffle_weight(w, layout=(16, 16))
    checks = 0
    # Calls opus_bmm directly rather than through _run_opus. That helper exists
    # to model the DSV4 mmajor path and so transposes what it is given; these
    # buffers are already batch-major, so routing them through it would mean
    # transposing them first only for the helper to transpose them back -- the
    # round trip is an identity on both shape and stride, leaving nothing but a
    # double negation to read past.
    for kid in _WAVE1_KIDS:
        for split in _WAVE1_SPLITS:
            out = torch.empty_like(ref)
            opus_bmm(
                x,
                w_sh,
                out,
                family="a8w8_mxscale_bmm",
                kid=int(kid),
                layout="mxscale_bmm",
                x_scale=xs,
                w_scale=ws,
                split_k=int(split),
            )
            torch.cuda.synchronize()
            torch.testing.assert_close(out, ref, rtol=0.02, atol=0.03)
            checks += 1
    return checks


def check_splitk_workspace():
    """Check baseline and sfpreload-fallback split-K workspace paths."""
    g, n, k = 2, 128, 2048
    checks = 0
    # kid77 is the ROCm 7.2.4 regression: its splitK=1 path keeps scale
    # preload, while D_OUT=void deliberately uses the same non-preload device
    # specialization as kid10.  M=128 makes both workspaces tightly sized.
    for kid, m in ((0, 32), (77, 128)):
        O_mx, xs_mx, xs_fp32 = _quant_per_token_e8m0(_block_varied((g, m, k), k))
        W_mx, ws_mx, ws_fp32 = _quant_block_e8m0(_block_varied((g, n, k), k))
        O_in = O_mx.transpose(0, 1)
        xs_in = xs_mx.transpose(0, 1)
        ref = run_torch(O_mx, W_mx, xs_fp32, ws_fp32).transpose(0, 1)

        auto_out = torch.empty((m, g, n), dtype=dtypes.bf16)
        _run_opus(O_in, W_mx, auto_out, xs_in, ws_mx, kid, split_k=2)

        workspace = torch.empty(2 * g * m * n, dtype=torch.float32)
        caller_out = torch.empty_like(auto_out)
        _run_opus(
            O_in,
            W_mx,
            caller_out,
            xs_in,
            ws_mx,
            kid,
            split_k=2,
            workspace=workspace,
        )
        torch.cuda.synchronize()
        for mode, out in (("automatic", auto_out), ("caller-owned", caller_out)):
            err = checkAllclose(
                ref,
                out.to(dtypes.fp32),
                rtol=1e-2,
                atol=1e-2,
                msg=f"MXFP8 BMM kid{kid} split-K {mode} workspace",
            )
            assert err <= _TILEN_REGRESSION_ERR_TOL, (
                f"kid{kid} split-K {mode} workspace mismatch ratio {err:.4%} "
                f"> {_TILEN_REGRESSION_ERR_TOL:.4%}"
            )
            checks += 1
        torch.testing.assert_close(auto_out, caller_out, rtol=0, atol=0)
    return checks


# --- m_align guard ---------------------------------------------------------
# Straddles every tile boundary in the family (B_M is 16/32/64/128/256) and every
# declared m_align (1 / B_M / 2*B_M), with aligned and unaligned M on both sides.
_ALIGN_MS = [1, 17, 48, 64, 96, 127, 128, 129, 200, 255, 256, 512]
_ALIGN_G = 2
# (N, K) candidates: the second entry serves the k1024-only pipeline kids.
_ALIGN_SHAPES = [(1024, 4096), (1024, 1024)]
_ALIGN_ERR_TOL = 0.003  # e8m0 quant floor is ~0.0014; same gate the tuner uses


def _align_kids():
    # Imported here so the sweep and the many scripts reusing the helpers above
    # never need the codegen package on sys.path.
    from csrc.opus_gemm.opus_gemm_common import a8w8_mxscale_bmm_kernel_lists

    return {
        int(kid): inst
        for fam in a8w8_mxscale_bmm_kernel_lists
        for kid, inst in fam.items()
    }


_ALIGN_INPUTS = {}


def _align_inputs(m, n, k, group_n, group_k):
    """Share inputs and their fp32 reference across kids with the same scale blocks."""
    key = (m, n, k, group_n, group_k)
    if key not in _ALIGN_INPUTS:
        g = _ALIGN_G
        O_mx, xs_mx, xs_fp32 = _quant_per_token_e8m0(
            _block_varied((g, m, k), k), group=group_k
        )
        W_mx, ws_mx, ws_fp32 = _quant_block_e8m0(
            _block_varied((g, n, k), k), group=group_k, group_n=group_n
        )
        ref = run_torch(
            O_mx, W_mx, xs_fp32, ws_fp32, group=group_k, group_n=group_n
        ).transpose(0, 1)
        _ALIGN_INPUTS[key] = (
            O_mx.transpose(0, 1),
            W_mx,
            shuffle_weight(W_mx, layout=(16, 16)),
            # The pickers are cached with the buffers they relay out, so each
            # layout is built once per shape rather than once per kid and M.
            _scale_picker(xs_mx, ws_mx, n, k),
            ref,
        )
    return _ALIGN_INPUTS[key]


def _align_run(kid, inst, m, n, k):
    """Return (ok, rel_err). ok False means the launcher refused the shape."""
    O_in, W_mx, W_sh, scale_for, ref = _align_inputs(
        m, n, k, inst.GROUP_N, inst.GROUP_K
    )
    # A preshuffled kid reading the row-major buffer does not fail, it just
    # returns a wrong answer, so the weight has to follow the kid -- and so must
    # the scales.
    W_in = W_sh if inst.needs_preshuffled_b else W_mx
    xs_in, ws_mx = scale_for(kid)
    # NaN-filled so a row the kernel never writes shows up as nan, not as a
    # plausible value that a mean error would dilute.
    Y = torch.full((m, _ALIGN_G, n), float("nan"), dtype=dtypes.bf16)
    try:
        _opus_gemm_a8w8_mxscale_bmm_launch_raw(
            O_in, W_in, Y, xs_in, ws_mx, workspace=None, kid=kid, split_k=1
        )
        torch.cuda.synchronize()
    except (RuntimeError, ValueError):
        # The launcher's AITER_CHECK on M surfaces here. Deliberately not a
        # blanket except: a harness bug must fail loudly, not read as a refusal.
        return False, 0.0
    d = (Y.to(dtypes.fp32) - ref).abs()
    # Per-row, not global: one wrong row out of a long M barely moves the mean.
    rows = d.flatten(1).mean(1) / (ref.abs().flatten(1).mean(1) + 1e-9)
    return True, rows.max().item()


def _align_pick_shape(kid, inst):
    """First (N, K) this kid accepts at an aligned M, or None if it accepts none."""
    for n, k in _ALIGN_SHAPES:
        if n % inst.B_N or k % inst.B_K:
            continue
        if _align_run(kid, inst, max(inst.m_align, inst.B_M), n, k)[0]:
            return n, k
    return None


def check_m_align():
    """Assert OpusGemmInstance.m_align matches what each mxscale BMM kid does.

    m_align says which M values a kid's launcher accepts (1 == it masks a partial
    M tile). Both the tuned caller's padded-M lookup and a
    tuner's candidate filter act on it, so a wrong value is not merely cosmetic:
    too strict hides the fastest kernel from tuning (kid326 lost ~9% at the DSV4
    wo_a decode shapes that way, while the runtime dispatched it at those very
    M), too loose makes both propose a kid whose launcher throws.

    For every kid this checks the declaration against observed behaviour: at an M
    the declaration accepts, the launch must succeed and match the dequantized
    fp32 reference; at an M it rejects, the launch must raise. Kids are never
    silently skipped -- an unrunnable kid is reported.

    Each kid gets the B buffer and the scale layout its family reads, so the
    reference check is a real correctness gate for the preshuffled and
    rearranged-scale kids too, and not an m_align check riding on a wrong answer.
    """
    kids = _align_kids()
    failures, unrunnable = [], []

    for kid, inst in sorted(kids.items()):
        shape = _align_pick_shape(kid, inst)
        if shape is None:
            unrunnable.append(kid)
            continue
        n, k = shape
        align = inst.m_align
        for m in _ALIGN_MS:
            ok, err = _align_run(kid, inst, m, n, k)
            if m % align == 0:
                if not ok:
                    failures.append(f"kid {kid}: m_align={align} but M={m} rejected")
                elif not (err <= _ALIGN_ERR_TOL):
                    failures.append(
                        f"kid {kid}: M={m} accepted but worst row rel err "
                        f"{err:.4f} > {_ALIGN_ERR_TOL}"
                    )
            elif ok:
                failures.append(
                    f"kid {kid}: m_align={align} claims M={m} unusable, "
                    f"but it ran (worst row rel err {err:.4f}) -- m_align too strict"
                )

    assert not unrunnable, (
        f"kids that ran on no test shape: {unrunnable}; extend _ALIGN_SHAPES so "
        f"the guard keeps covering them"
    )
    assert not failures, "m_align disagrees with the launcher:\n  " + "\n  ".join(
        failures
    )
    return len(kids)


def main():
    # This module is also imported by pytest discovery.  Keep the CLI's
    # CUDA-default convenience local to the standalone process so importing
    # the helpers cannot change unrelated tests' default tensor device.
    torch.set_default_device("cuda")
    if get_gfx() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "opus mxscale flatmm BMM unsupported on %s; skipping", get_gfx()
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="opus fp8 e8m0 mxscale flatmm split-K BMM test",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=str,
        nargs="*",
        default=["bf16"],
        choices=["bf16", "fp32"],
        help="output dtype(s) to sweep (default: bf16)",
    )
    parser.add_argument(
        "-g",
        "--groups",
        type=int,
        nargs="*",
        default=[2, 8],
        help="batch group counts to sweep (DSV4 wo_a G; default: 2)",
    )
    parser.add_argument(
        "-s",
        "--mnk",
        type=dtypes.str2tuple,
        nargs="*",
        default=[
            (1, 1024, 4096),
            (16, 1024, 4096),
            (128, 1024, 4096),
            (256, 1024, 4096),
            (512, 1024, 4096),
            (8192, 1024, 4096),
            (16384, 1024, 4096),
        ],
        help="(m,n,k) shapes to sweep",
    )
    parser.add_argument(
        "--check-m-align",
        action="store_true",
        help="run the every-kid m_align guard instead of the perf sweep",
    )
    args = parser.parse_args()

    n_tilen_checks = check_tilen_column_map()
    aiter.logger.info(
        "tileN column mapping passed for %d kid/layout combinations", n_tilen_checks
    )
    n_workspace_checks = check_splitk_workspace()
    aiter.logger.info(
        "MXFP8 BMM split-K workspace checks passed (%d paths)", n_workspace_checks
    )
    n_mx32_kids = check_mx32_kids()
    aiter.logger.info("GROUP_K=32 MX quantisation passed for %d kids", n_mx32_kids)
    n_mx1x32_kids = check_mx1x32_kids()
    aiter.logger.info(
        "1x32 row-major MX quantisation passed for %d kids", n_mx1x32_kids
    )
    n_wave1 = check_wave1_group128()
    aiter.logger.info(
        "wave1 bpreshuffle group128 passed for %d kid/split pairs", n_wave1
    )
    n_long_k = check_long_k_kids()
    aiter.logger.info("long-K pipeline kids passed for %d kid/shape pairs", n_long_k)
    n_compact = check_compact_row_b_kids()
    aiter.logger.info("row-major compact kids passed for %d kid/shape pairs", n_compact)

    if args.check_m_align:
        try:
            n_kids = check_m_align()
        except AssertionError as exc:
            aiter.logger.error("m_align guard FAILED: %s", exc)
            sys.exit(1)
        aiter.logger.info(
            "m_align matches launcher behaviour for all %d mxscale BMM kids", n_kids
        )
        return

    for dtype in args.dtype:
        df = []
        df_bf = []
        for g, (m, n, k) in itertools.product(args.groups, args.mnk):
            df.append(test_mxscale_bmm(g, m, n, k, dtype))
            df_bf.append(test_mxscale_bmm_batch_first(g, m, n, k, dtype))
        aiter.logger.info(
            "opus mxscale flatmm BMM summary (dtype=%s):\n%s",
            dtype,
            pd.DataFrame(df).to_markdown(index=False),
        )
        aiter.logger.info(
            "opus mxscale flatmm BMM batch-first (batch-major) summary "
            "(dtype=%s):\n%s",
            dtype,
            pd.DataFrame(df_bf).to_markdown(index=False),
        )


if __name__ == "__main__":
    main()
