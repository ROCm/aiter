# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Regression + perf sweep for the gfx950 opus FP8 blockscale grouped GEMMs.

The four DeepGEMM-interface entry points of ``aiter.ops.opus`` (the three GEMMs of a MoE
grouped linear in training):

    m_grouped_fp8_blockscale_gemm_nt_contiguous   fwd    Y  = X W^T
    m_grouped_fp8_blockscale_gemm_nn_contiguous   dgrad  dX = dY W
    m_grouped_fp8_blockscale_gemm_nt_masked       fwd, [G, max_m, K] activations
    k_grouped_fp8_blockscale_gemm_tn_contiguous   wgrad  dW (+)= dY^T X

The reference dequantizes the FP8 operands with their E8M0 block scales and multiplies group
by group in torch; it shares nothing with the kernels' tile / plan logic.

Tolerance. Every element is checked against ``rtol * |ref| + DOT_EPS * sum_i |a_i b_i|``.
The second term is the dot product's own magnitude. The scaled FP8 MFMA does not add its 128
products exactly: one product is exact, but a product far below the largest one of its dot
loses low bits. Measured on gfx950 with these kernels (K-grouped fp32 d, one K tile): 0 for 1
term, up to 1.5e-4 of sum |a_i b_i| for 3 .. 8 terms, 1.8e-5 for a full 128 (3.1e-4 of the
largest term at worst), the same with all scales 1, and the same figures through
aiter.batched_gemm_a8w8_mxscale (another kernel on the same MFMA). The E8M0 scales here span 2^10 per
operand, so a result is routinely a small difference of much larger terms and an absolute
``atol=1e-2`` says nothing at that scale (csrc/opus_gemm/opus_bmm_mxscale_tune.py: correct
kids sit at a ~1e-4 mismatch fraction). DOT_EPS = 2^-11 bounds the measured error with a
margin; the tables still report the mismatch fraction at the usual rtol = atol = 1e-2 as
``err`` and the worst accumulation error as ``acc err``. A misplaced row, scale block or
segment is off by whole terms of a tile, far above DOT_EPS at the sizes checked here.

``main()`` first runs the correctness cases the sweep does not reach (empty groups, row counts
that are not a multiple of the 256-row tile, in-place accumulation, an explicit split, a group
of 32768 segments, the plan kernels launched back to back, the host layout checks with
check_layout=True, the plan kernels' traps on an illegal layout without it (child processes),
the launcher's shape limits, a broadcast weight scale, FakeTensor / meta tracing) and then the
perf sweep, one
markdown table per pass. A weight ``W [N, K]`` gives the three GEMMs of a layer:

    fwd    M_e x N x K     a [G M_e, K], b [G, N, K]
    dgrad  M_e x K x N     a [G M_e, N], b [G, N, K] as stored
    wgrad  N x K x M_e     a [G M_e, N], b [G M_e, K], d [G, N, K]

Usage:
    python3 op_tests/test_opus_a8w8_blockscale_grouped_gemm.py
    python3 op_tests/test_opus_a8w8_blockscale_grouped_gemm.py -g 32 -b 64 512 8192 -s 4096,6144 6144,2048
    python3 op_tests/test_opus_a8w8_blockscale_grouped_gemm.py -g 112 -s 6144,3584 3584,3072 --passes wgrad -d fp32
"""

import argparse
import itertools
import os
import resource
import subprocess
import sys

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.opus import (
    k_grouped_fp8_blockscale_gemm_tn_contiguous,
    m_grouped_fp8_blockscale_gemm_nn_contiguous,
    m_grouped_fp8_blockscale_gemm_nt_contiguous,
    m_grouped_fp8_blockscale_gemm_nt_masked,
)
from aiter.ops.opus.gemm_op_a8w8_blockscale_grouped import (
    _check_k_grouped_layout,
    _check_m_grouped_layout,
)
from aiter.test_common import benchmark, checkAllclose, run_perftest

SUPPORTED_GFX = ["gfx950"]  # the images are gfx950 .co
ALIGN = 128  # rows a group is aligned to; also the scale block
_DT = {"fp32": dtypes.fp32, "bf16": dtypes.bf16}
DEV = "cuda"
DOT_EPS = 2.0**-11  # accumulation error allowed, of sum |a_i b_i| (see Tolerance)
_RTOL = {dtypes.bf16: 1e-2, dtypes.fp32: 1e-6}  # rounding of d itself


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def rand_fp8(*shape):
    return torch.randn(*shape, device=DEV).to(dtypes.fp8)


def rand_e8m0(*shape):
    """E8M0 scales 2^-6 .. 2^4 (one byte, bias 127)."""
    return torch.randint(121, 132, shape, dtype=torch.uint8, device=DEV)


def e8m0_value(scale, dtype):
    return torch.exp2(scale.view(torch.uint8).to(dtype) - 127)


def m_layout(rows, *, padded=True):
    """M-grouped row ids and group starts for packed or 128-row padded storage."""
    layout, first = [], []
    for g, r in enumerate(rows):
        first.append(len(layout))
        layout += [g] * r
        if padded:
            layout += [-1] * (-r % ALIGN)
    return torch.tensor(layout, dtype=torch.int32, device=DEV), first


def k_first_rows(rows):
    """First row of each group of a K-grouped GEMM and R (groups ALIGN-row aligned)."""
    first, off = [], 0
    for r in rows:
        first.append(off)
        off += -(-r // ALIGN) * ALIGN
    return first, off


def m_grouped_inputs(kind, rows, n, k, max_m=None, *, padded=True):
    """Operands as the model stores them. a_scale is the transposed per_1x128 scale (storage
    [K/128, M]); the NN weight and its scale are the NT ones as stored, [G, N_w, K_w].
    """
    g = len(rows)
    n128 = (n + ALIGN - 1) // ALIGN
    if kind == "masked":
        a = rand_fp8(g, max_m, k)
        a_scale = rand_e8m0(g, k // ALIGN, max_m).transpose(1, 2)
    else:
        m = sum(r + (-r % ALIGN) for r in rows) if padded else sum(rows)
        a = rand_fp8(m, k)
        a_scale = rand_e8m0(k // ALIGN, m).t()
    if kind == "nn":
        b, b_scale = rand_fp8(g, k, n), rand_e8m0(g, k // ALIGN, n128)
    else:
        b, b_scale = rand_fp8(g, n, k), rand_e8m0(g, n128, k // ALIGN)
    return a, a_scale, b, b_scale


# ---------------------------------------------------------------------------
# Reference (torch, not timed)
# ---------------------------------------------------------------------------
def run_torch_m_grouped(
    kind, a, a_scale, b, b_scale, rows, first, dtype=dtypes.fp32, magnitude=False
):
    """[reference rows [r, N] of each group]: (a * a_scale) @ (b[g] * b_scale[g])^(T).
    magnitude: sum_i |a_i b_i| of every element instead."""
    if magnitude:
        a, b = a.to(dtype).abs(), b.to(dtype).abs()
    out = []
    for g, (r, r0) in enumerate(zip(rows, first)):
        if kind == "masked":
            ag, sg = a[g, :r], a_scale[g, :r]
        else:
            ag, sg = a[r0 : r0 + r], a_scale[r0 : r0 + r]
        af = ag.to(dtype) * e8m0_value(sg, dtype).repeat_interleave(ALIGN, 1)
        sb = e8m0_value(b_scale[g], dtype)
        sb = sb.repeat_interleave(ALIGN, 0).repeat_interleave(ALIGN, 1)
        bf = b[g].to(dtype) * sb[: b.size(1), : b.size(2)]
        out.append(af @ (bf if kind == "nn" else bf.t()))
    return out


def run_torch_k_grouped(
    a, a_scale, b, b_scale, rows, c=None, dtype=dtypes.fp32, magnitude=False
):
    """[G, M, N]: (c[g] +) (a * a_scale)[rows of g].T @ (b * b_scale)[rows of g].
    magnitude: sum_i |a_i b_i| of every element instead."""
    if magnitude:
        a, b = a.to(dtype).abs(), b.to(dtype).abs()
    first, _ = k_first_rows(rows)
    af = a.to(dtype) * e8m0_value(a_scale, dtype).repeat_interleave(ALIGN, 0)
    bf = b.to(dtype) * e8m0_value(b_scale, dtype).repeat_interleave(ALIGN, 0)
    out = torch.stack(
        [af[r0 : r0 + r].t() @ bf[r0 : r0 + r] for r, r0 in zip(rows, first)]
    )
    return out if c is None else out + c.to(dtype)


def check(ref, mag, out, msg):
    """Assert every element of out within rtol |ref| + DOT_EPS mag of ref. Returns the mismatch
    fraction at the usual rtol = atol = 1e-2 (reported, not asserted: see Tolerance) and the
    worst accumulation error relative to mag."""
    ref, mag = ref.to(torch.float64), mag.to(torch.float64)
    delta = (out.to(torch.float64) - ref).abs()
    rounding = _RTOL[out.dtype] * ref.abs()
    bad = ~torch.isfinite(out) | (delta > rounding + DOT_EPS * mag)
    worst = float(((delta - rounding).clamp(min=0) / mag.clamp(min=1e-30)).max())
    assert not bool(bad.any()), (
        f"{msg}: {int(bad.sum())} of {bad.numel()} elements outside "
        f"rtol |ref| + DOT_EPS sum|a_i b_i| (worst {worst:.2e} of the magnitude)"
    )
    err = checkAllclose(ref.to(dtypes.fp32), out.to(dtypes.fp32), msg=msg)
    return err, worst


def m_grouped_valid(kind, d, rows, first):
    """The rows of d the reference covers, stacked group by group."""
    if kind == "masked":
        return torch.cat([d[g, :r] for g, r in enumerate(rows)])
    return torch.cat([d[r0 : r0 + r] for r, r0 in zip(rows, first)])


def m_grouped_expect(kind, a, a_scale, b, b_scale, rows, first, dtype=dtypes.fp32):
    """(reference, magnitude) of the valid rows, stacked as m_grouped_valid."""
    return tuple(
        torch.cat(
            run_torch_m_grouped(
                kind, a, a_scale, b, b_scale, rows, first, dtype, magnitude
            )
        )
        for magnitude in (False, True)
    )


def k_grouped_expect(a, a_scale, b, b_scale, rows, dtype=dtypes.fp32):
    """(reference, magnitude) [G, M, N] without a source."""
    return tuple(
        run_torch_k_grouped(a, a_scale, b, b_scale, rows, None, dtype, magnitude)
        for magnitude in (False, True)
    )


_M_GROUPED = {
    "nt": m_grouped_fp8_blockscale_gemm_nt_contiguous,
    "nn": m_grouped_fp8_blockscale_gemm_nn_contiguous,
}


# ---------------------------------------------------------------------------
# Correctness cases the sweep does not reach
# ---------------------------------------------------------------------------
def check_m_grouped_edges():
    """NT / NN contiguous: an empty group, group sizes off the 256-row tile (and M off it), one
    and three K tiles, both tile widths (N % 256 == 0 -> 256, else 128), both scale dtypes.
    """
    rows = [100, 0, 300, 256, 1, 128, 384]
    for kind, n, k in itertools.product(("nt", "nn"), (256, 384), (128, 384)):
        a, a_scale, b, b_scale = m_grouped_inputs(kind, rows, n, k)
        layout, first = m_layout(rows)
        assert a.shape[0] % 256 != 0
        d = torch.empty(a.shape[0], n, dtype=dtypes.bf16, device=DEV)
        _M_GROUPED[kind](a, a_scale, b, b_scale, d, layout)
        ref, mag = m_grouped_expect(
            kind, a, a_scale, b, b_scale, rows, first, torch.float64
        )
        out = m_grouped_valid(kind, d, rows, first)
        check(ref, mag, out, f"m_grouped {kind} n={n} k={k}")
        # the same scales typed float8_e8m0fnu
        d2 = torch.empty_like(d)
        _M_GROUPED[kind](
            a,
            a_scale.view(dtypes.fp8_e8m0),
            b,
            b_scale.view(dtypes.fp8_e8m0),
            d2,
            layout,
        )
        assert torch.equal(
            out, m_grouped_valid(kind, d2, rows, first)
        ), f"m_grouped {kind}: the e8m0 dtype changes the result"


def check_m_grouped_masked():
    """Masked: full, empty and partial groups, max_m off the 256-row tile; rows at and past
    masked_m[g] keep their contents; the result equals the contiguous GEMM of the same data.
    """
    rows, max_m = [320, 0, 77, 300, 64, 128], 320
    zero = [0] * len(rows)
    for n, k in itertools.product((256, 384), (128, 384)):
        a, a_scale, b, b_scale = m_grouped_inputs("masked", rows, n, k, max_m)
        masked_m = torch.tensor(rows, dtype=torch.int32, device=DEV)
        d = torch.full((len(rows), max_m, n), 777.0, dtype=dtypes.bf16, device=DEV)
        m_grouped_fp8_blockscale_gemm_nt_masked(
            a, a_scale, b, b_scale, d, masked_m, max(rows)
        )
        ref, mag = m_grouped_expect(
            "masked", a, a_scale, b, b_scale, rows, zero, torch.float64
        )
        out = m_grouped_valid("masked", d, rows, zero)
        check(ref, mag, out, f"m_grouped masked n={n} k={k}")
        for g, r in enumerate(rows):
            assert bool((d[g, r:] == 777.0).all()), f"masked: group {g} wrote past {r}"

        # contiguous on the same rows: bit-identical
        layout, first = m_layout(rows)
        m = layout.numel()
        ac = torch.zeros(m, k, device=DEV).to(dtypes.fp8)
        sc = torch.full((k // ALIGN, m), 127, dtype=torch.uint8, device=DEV)
        for g, (r, r0) in enumerate(zip(rows, first)):
            ac[r0 : r0 + r] = a[g, :r]
            sc[:, r0 : r0 + r] = a_scale[g, :r].t()
        dc = torch.empty(m, n, dtype=dtypes.bf16, device=DEV)
        m_grouped_fp8_blockscale_gemm_nt_contiguous(ac, sc.t(), b, b_scale, dc, layout)
        assert torch.equal(
            out, m_grouped_valid("nt", dc, rows, first)
        ), "masked and contiguous disagree"


_BOUNDARY_ROWS = (0, 1, 3, 15, 17, 63, 65, 127, 128, 129, 255, 256, 257, 513, 0)


def check_m_grouped_compact():
    """One launch mixes group boundaries and an odd N, for each M-grouped interface."""
    rows, k = _BOUNDARY_ROWS, 640
    sentinel = -512.0
    for kind, n, padded in itertools.product(
        ("nt", "nn"), (1, 129, 257), (False, True)
    ):
        a, a_scale, b, b_scale = m_grouped_inputs(kind, rows, n, k, padded=padded)
        layout, first = m_layout(rows, padded=padded)
        buf = torch.full((a.size(0) + 1, n), sentinel, dtype=dtypes.bf16, device=DEV)
        d = buf[:-1]
        _M_GROUPED[kind](a, a_scale, b, b_scale, d, layout, check_layout=True)
        ref, mag = m_grouped_expect(
            kind, a, a_scale, b, b_scale, rows, first, torch.float64
        )
        check(
            ref,
            mag,
            m_grouped_valid(kind, d, rows, first),
            f"{kind} n={n} padded={padded}",
        )
        assert bool((d[layout < 0] == sentinel).all()) and bool(
            (buf[-1] == sentinel).all()
        )

    for n, max_m in ((3, 17), (129, 257), (257, 513)):
        sizes = [min(r, max_m) for r in rows]
        g = len(sizes)
        a, a_scale, b, b_scale = m_grouped_inputs("masked", sizes, n, k, max_m)
        mask = torch.tensor(sizes, dtype=torch.int32, device=DEV)
        d = torch.full((g, max_m, n), sentinel, dtype=dtypes.bf16, device=DEV)
        m_grouped_fp8_blockscale_gemm_nt_masked(a, a_scale, b, b_scale, d, mask, max_m)
        ref, mag = m_grouped_expect(
            "masked", a, a_scale, b, b_scale, sizes, [0] * g, torch.float64
        )
        check(
            ref,
            mag,
            m_grouped_valid("masked", d, sizes, None),
            f"masked n={n} max_m={max_m}",
        )
        for group, size in enumerate(sizes):
            assert bool((d[group, size:] == sentinel).all())


def check_broadcast_b_scale():
    """One b_scale (and one b) shared by every group through expand (stride(0) == 0) gives the
    result of the same scale stored G times: a group's range of scales comes from its shape, not
    from the distance to the next group. N spans several tiles (256 and 128 wide)."""
    rows, k, max_m = (
        [100, 300, 256],
        384,
        320,
    )  # max_m: a multiple of 16 (the x_scale pitch)
    g = len(rows)
    layout, first = m_layout(rows)
    for kind, n in itertools.product(("nt", "nn", "masked"), (512, 384)):
        a, a_scale, b, b_scale = m_grouped_inputs(kind, rows, n, k, max_m)
        shared_b = b[:1].expand(g, -1, -1)
        shared_scale = b_scale[:1].expand(g, -1, -1)
        assert shared_scale.stride(0) == 0

        def run(b, b_scale, kind=kind, n=n, a=a, a_scale=a_scale):
            if kind == "masked":
                d = torch.zeros(g, max_m, n, dtype=dtypes.bf16, device=DEV)
                masked_m = torch.tensor(rows, dtype=torch.int32, device=DEV)
                m_grouped_fp8_blockscale_gemm_nt_masked(
                    a, a_scale, b, b_scale, d, masked_m, max_m
                )
            else:
                d = torch.zeros(a.shape[0], n, dtype=dtypes.bf16, device=DEV)
                _M_GROUPED[kind](a, a_scale, b, b_scale, d, layout)
            return m_grouped_valid(kind, d, rows, first)

        want_b, want_scale = shared_b.contiguous(), shared_scale.contiguous()
        ref, mag = m_grouped_expect(
            kind, a, a_scale, want_b, want_scale, rows, first, torch.float64
        )
        out = run(want_b, want_scale)
        check(ref, mag, out, f"m_grouped {kind} n={n}: one scale stored {g} times")
        for name, args in {
            "b_scale": (want_b, shared_scale),
            "b and b_scale": (shared_b, shared_scale),
        }.items():
            assert torch.equal(
                out, run(*args)
            ), f"m_grouped {kind} n={n}: a broadcast {name} changes the result"


def check_k_grouped_edges():
    """wgrad: an empty group, M off the 256-row tile, bf16 and fp32 d, fp32 with a source, with
    d itself as the source (main_grad +=), with an explicit split, and split == no split.
    """
    rows, m, n = [300, 0, 128, 1000], 400, 512
    _, r_total = k_first_rows(rows)
    a, b = rand_fp8(r_total, m), rand_fp8(r_total, n)
    a_scale, b_scale = rand_e8m0(r_total // ALIGN, m), rand_e8m0(r_total // ALIGN, n)
    layout = torch.tensor(rows, dtype=torch.int32, device=DEV)
    ref, mag = k_grouped_expect(a, a_scale, b, b_scale, rows, torch.float64)
    assert float(mag[1].max()) == 0.0

    d = torch.full((len(rows), m, n), 777.0, dtype=dtypes.bf16, device=DEV)
    k_grouped_fp8_blockscale_gemm_tn_contiguous(a, a_scale, b, b_scale, d, layout)
    check(ref, mag, d, "k_grouped bf16")
    assert bool((d[1] == 0).all()), "an empty group must be zero"

    c = torch.randn(len(rows), m, n, device=DEV)
    for seg_len in (None, 0, 128, 256):
        tag = f"k_grouped fp32 seg_len={seg_len}"
        d = torch.full((len(rows), m, n), 777.0, dtype=dtypes.fp32, device=DEV)
        k_grouped_fp8_blockscale_gemm_tn_contiguous(
            a, a_scale, b, b_scale, d, layout, seg_len=seg_len
        )
        check(ref, mag, d, tag)

        d_src = torch.full_like(d, 777.0)
        k_grouped_fp8_blockscale_gemm_tn_contiguous(
            a, a_scale, b, b_scale, d_src, layout, c=c, seg_len=seg_len
        )
        check(ref + c, mag + c.abs(), d_src, tag + " c")
        assert torch.equal(d_src[1], c[1]), "an empty group must copy its source"

        # main_grad += : twice, so the second launch reads what the first wrote
        grad = c.clone()
        for _ in range(2):
            k_grouped_fp8_blockscale_gemm_tn_contiguous(
                a, a_scale, b, b_scale, grad, layout, c=grad, seg_len=seg_len
            )
        check(2 * ref + c, 2 * mag + c.abs(), grad, tag + " c is d")
        assert torch.equal(grad[1], c[1]), "an empty group must leave main_grad alone"

        # the segments of a tile add in order: bit-reproducible
        again = torch.empty_like(d)
        k_grouped_fp8_blockscale_gemm_tn_contiguous(
            a, a_scale, b, b_scale, again, layout, seg_len=seg_len
        )
        assert torch.equal(d, again), tag + ": not reproducible"


def check_k_grouped_compact():
    """Odd pitches in both operands and scales, including partial source and output vectors."""
    rows, sentinel = _BOUNDARY_ROWS, -512.0
    _, r_total = k_first_rows(rows)
    layout = torch.tensor(rows, dtype=torch.int32, device=DEV)
    launch = k_grouped_fp8_blockscale_gemm_tn_contiguous
    for m, n in ((1, 3), (17, 256), (129, 257), (257, 129)):
        a, b = rand_fp8(r_total, m), rand_fp8(r_total, n)
        a_scale = rand_e8m0(r_total // ALIGN, m)
        b_scale = rand_e8m0(r_total // ALIGN, n)
        ref, mag = k_grouped_expect(a, a_scale, b, b_scale, rows, torch.float64)
        d = torch.full((len(rows), m, n), sentinel, dtype=dtypes.bf16, device=DEV)
        launch(a, a_scale, b, b_scale, d, layout)
        check(ref, mag, d, f"compact TN bf16 m={m} n={n}")

        # Exercise both compact FP32 output and a view with guard columns. The latter
        # catches stores crossing N on rows other than the last one in each tile.
        for seg, pitch in ((128, n), (256, n + 2)):
            buf = torch.full(
                (len(rows), m, pitch), sentinel, dtype=dtypes.fp32, device=DEV
            )
            d = buf[..., :n]
            c = torch.randn_like(buf)[..., :n]
            tag = f"compact TN fp32 m={m} n={n} seg_len={seg}"
            launch(a, a_scale, b, b_scale, d, layout, c=c, seg_len=seg)
            check(ref + c, mag + c.abs(), d, tag)
            d.copy_(c)
            launch(a, a_scale, b, b_scale, d, layout, c=d, seg_len=seg)
            check(ref + c, mag + c.abs(), d, tag + " in place")
            assert bool((buf[..., n:] == sentinel).all())


def check_k_grouped_packed_tokens():
    """Mixed K_g with separate operand and scale starts, including split-K."""
    rows, m, n = _BOUNDARY_ROWS, 129, 257
    first, r_total = k_first_rows(rows)
    a, b = rand_fp8(r_total, m), rand_fp8(r_total, n)
    a_scale, b_scale = rand_e8m0(r_total // ALIGN, m), rand_e8m0(r_total // ALIGN, n)
    ref, mag = k_grouped_expect(a, a_scale, b, b_scale, rows, torch.float64)
    # Remove the operand padding from the reference inputs, keeping group-local scale blocks.
    a, b = (
        torch.cat(
            [x[r0 : r0 + r].view(torch.uint8) for r, r0 in zip(rows, first)]
        ).view(x.dtype)
        for x in (a, b)
    )
    layout = torch.tensor(rows, dtype=torch.int32, device=DEV)
    launch = k_grouped_fp8_blockscale_gemm_tn_contiguous
    for dtype, seg_len in ((dtypes.bf16, 0), (dtypes.fp32, 128), (dtypes.fp32, 256)):
        d = torch.full((len(rows), m, n), -512.0, dtype=dtype, device=DEV)
        launch(a, a_scale, b, b_scale, d, layout, pad=False, seg_len=seg_len)
        check(ref, mag, d, f"packed-token TN {dtype} seg_len={seg_len}")

    _raises(
        "scale rows",
        launch,
        a,
        a_scale[:-1],
        b,
        b_scale[:-1],
        d,
        layout,
        pad=False,
        check_layout=True,
    )
    _raises(
        "a / b have R",
        launch,
        a[:-1],
        a_scale,
        b[:-1],
        b_scale,
        d,
        layout,
        pad=False,
        check_layout=True,
    )


def check_repeated_launches(iters=24):
    """The plan kernels run on the stream right before their GEMM and nothing synchronizes in
    between (check_layout=False): launch back to back with a different layout every time (the
    wrapper's workspace is released as soon as a call returns), and only then compare.
    """
    gen = torch.Generator().manual_seed(0)
    g, n, k = 6, 256, 256
    jobs = []
    for _ in range(iters):
        rows = torch.randint(0, 400, (g,), generator=gen).tolist()
        rows[0] = max(rows[0], 1)
        a, a_scale, b, b_scale = m_grouped_inputs("nt", rows, n, k)
        layout, first = m_layout(rows)
        d = torch.empty(a.shape[0], n, dtype=dtypes.bf16, device=DEV)
        m_grouped_fp8_blockscale_gemm_nt_contiguous(
            a, a_scale, b, b_scale, d, layout, check_layout=False
        )
        jobs.append((a, a_scale, b, b_scale, rows, first, d))
    for i, (a, a_scale, b, b_scale, rows, first, d) in enumerate(jobs):
        ref, mag = m_grouped_expect(
            "nt", a, a_scale, b, b_scale, rows, first, torch.float64
        )
        check(ref, mag, m_grouped_valid("nt", d, rows, first), f"m_grouped launch {i}")

    m = 256
    jobs = []
    for _ in range(iters):
        rows = torch.randint(0, 700, (g,), generator=gen).tolist()
        rows[0] = max(rows[0], 1)
        _, r_total = k_first_rows(rows)
        a, b = rand_fp8(r_total, m), rand_fp8(r_total, n)
        a_scale = rand_e8m0(r_total // ALIGN, m)
        b_scale = rand_e8m0(r_total // ALIGN, n)
        layout = torch.tensor(rows, dtype=torch.int32, device=DEV)
        d = torch.zeros(g, m, n, dtype=dtypes.fp32, device=DEV)
        k_grouped_fp8_blockscale_gemm_tn_contiguous(
            a, a_scale, b, b_scale, d, layout, c=d, seg_len=128, check_layout=False
        )
        jobs.append((a, a_scale, b, b_scale, rows, d))
    for i, (a, a_scale, b, b_scale, rows, d) in enumerate(jobs):
        ref, mag = k_grouped_expect(a, a_scale, b, b_scale, rows, torch.float64)
        check(ref, mag, d, f"k_grouped launch {i}")


def _raises(match, fn, *args, error=ValueError, **kwargs):
    try:
        fn(*args, **kwargs)
    except error as raised:
        assert match in str(raised), f"expected {match!r} in {raised}"
        return
    raise AssertionError(f"no {error.__name__} ({match!r}) from {fn.__name__}")


def check_k_grouped_many_segments(segs=32768):
    """wgrad fp32 split into segs segments of one group: the segment count takes bit 15 of its
    16-bit field (read signed, the tiles after the first waited forever). The reference is summed
    in chunks of rows."""
    r_total, m, n = segs * ALIGN, 256, 256
    a, b = rand_fp8(r_total, m), rand_fp8(r_total, n)
    a_scale, b_scale = rand_e8m0(segs, m), rand_e8m0(segs, n)
    layout = torch.tensor([r_total], dtype=torch.int32, device=DEV)
    c = torch.randn(1, m, n, device=DEV)
    d = torch.full((1, m, n), 777.0, dtype=dtypes.fp32, device=DEV)
    k_grouped_fp8_blockscale_gemm_tn_contiguous(
        a, a_scale, b, b_scale, d, layout, c=c, seg_len=ALIGN
    )
    ref, mag = c.to(torch.float64), c.abs().to(torch.float64)
    step = 2048 * ALIGN
    for r0 in range(0, r_total, step):
        rows = min(step, r_total - r0)
        r, s = slice(r0, r0 + rows), slice(r0 // ALIGN, (r0 + rows) // ALIGN)
        part = k_grouped_expect(
            a[r], a_scale[s], b[r], b_scale[s], [rows], torch.float64
        )
        ref, mag = ref + part[0], mag + part[1]
    check(ref, mag, d, f"k_grouped fp32 {segs} segments")


def check_launcher_limits():
    """Shapes the kernels cannot run are a RuntimeError of the launcher, nothing is launched."""
    # M-grouped K == 0 (0 is a multiple of 128): no K tile to compute
    layout, _ = m_layout([128, 64])
    m = layout.numel()
    a = torch.empty(m, 0, dtype=dtypes.fp8, device=DEV)
    a_scale = torch.empty(0, m, dtype=torch.uint8, device=DEV).t()
    b = torch.empty(2, 256, 0, dtype=dtypes.fp8, device=DEV)
    b_scale = torch.empty(2, 2, 0, dtype=torch.uint8, device=DEV)
    d = torch.full((m, 256), 777.0, dtype=dtypes.bf16, device=DEV)
    _raises(
        "positive multiple of 128",
        m_grouped_fp8_blockscale_gemm_nt_contiguous,
        a,
        a_scale,
        b,
        b_scale,
        d,
        layout,
        error=RuntimeError,
    )
    # K-grouped: 65535 full segments do not fit the 16-bit segment fields
    segs, m, n = 65535, 256, 256
    a = torch.empty(segs * ALIGN, m, dtype=dtypes.fp8, device=DEV)
    b = torch.empty(segs * ALIGN, n, dtype=dtypes.fp8, device=DEV)
    a_scale = torch.empty(segs, m, dtype=torch.uint8, device=DEV)
    b_scale = torch.empty(segs, n, dtype=torch.uint8, device=DEV)
    d32 = torch.full((1, m, n), 777.0, dtype=dtypes.fp32, device=DEV)
    _raises(
        "at most 65534",
        k_grouped_fp8_blockscale_gemm_tn_contiguous,
        a,
        a_scale,
        b,
        b_scale,
        d32,
        torch.tensor([segs * ALIGN], dtype=torch.int32, device=DEV),
        seg_len=ALIGN,
        error=RuntimeError,
    )
    # masked: an expanded d (stride(0) == 0) would have every group write d[0]
    rows, max_m = [128, 64], 128
    a, a_scale, b, b_scale = m_grouped_inputs("masked", rows, 256, 128, max_m)
    one = torch.full((1, max_m, 256), 777.0, dtype=dtypes.bf16, device=DEV)
    _raises(
        "overlap",
        m_grouped_fp8_blockscale_gemm_nt_masked,
        a,
        a_scale,
        b,
        b_scale,
        one.expand(len(rows), -1, -1),
        torch.tensor(rows, dtype=torch.int32, device=DEV),
        max_m,
        error=RuntimeError,
    )
    torch.cuda.synchronize()
    assert bool((d == 777.0).all()) and bool((d32 == 777.0).all())
    assert bool((one == 777.0).all())


def check_traced():
    """FakeTensor (torch.compile's tracing) and meta tensors go through every entry point: no
    device is selected or read back (check_layout included), nothing is launched."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    g, m, n, k = 2, 256, 256, 128

    def call_all(dev):
        def fp8(*shape):
            return torch.empty(*shape, dtype=dtypes.fp8, device=dev)

        def u8(*shape):
            return torch.empty(*shape, dtype=torch.uint8, device=dev)

        def i32(*shape):
            return torch.empty(*shape, dtype=torch.int32, device=dev)

        def out(*shape, dtype=dtypes.bf16):
            return torch.empty(*shape, dtype=dtype, device=dev)

        for check_layout in (False, True):
            m_grouped_fp8_blockscale_gemm_nt_contiguous(
                fp8(m, k),
                u8(k // ALIGN, m).t(),
                fp8(g, n, k),
                u8(g, n // ALIGN, k // ALIGN),
                out(m, n),
                i32(m),
                check_layout=check_layout,
            )
            m_grouped_fp8_blockscale_gemm_nn_contiguous(
                fp8(m, k),
                u8(k // ALIGN, m).t(),
                fp8(g, k, n),
                u8(g, k // ALIGN, n // ALIGN),
                out(m, n),
                i32(m),
                check_layout=check_layout,
            )
            for dtype in (dtypes.bf16, dtypes.fp32):
                for pad, r, s in ((True, m, m // ALIGN), (False, 8, 2)):
                    k_grouped_fp8_blockscale_gemm_tn_contiguous(
                        fp8(r, k),
                        u8(s, k),
                        fp8(r, n),
                        u8(s, n),
                        out(g, k, n, dtype=dtype),
                        i32(g),
                        pad=pad,
                        check_layout=check_layout,
                    )
        m_grouped_fp8_blockscale_gemm_nt_masked(
            fp8(g, m, k),
            u8(g, k // ALIGN, m).transpose(1, 2),
            fp8(g, n, k),
            u8(g, n // ALIGN, k // ALIGN),
            out(g, m, n),
            i32(g),
            m,
        )

    with FakeTensorMode():
        call_all(DEV)
    call_all("meta")


def check_layout_validation():
    """check_layout=True: a layout the kernels cannot run is a ValueError on the host, before any
    launch."""

    def layout(values):
        return torch.tensor(values, dtype=torch.int32, device=DEV)

    # M-grouped contiguous
    good = [0] * 100 + [-1] * 28 + [2] * 128 + [1] * 128
    _check_m_grouped_layout(layout(good), 3)
    _check_m_grouped_layout(layout([-1] * 256), 3)
    _check_m_grouped_layout(layout([1] * 256), 2)
    _check_m_grouped_layout(layout([0] * 100 + [1] * 156), 2)
    _raises(
        "not consecutive",
        _check_m_grouped_layout,
        layout([0] * 100 + [-1] + [0] * 27),
        1,
    )
    _raises(
        "not consecutive",
        _check_m_grouped_layout,
        layout([0] * 128 + [1] * 128 + [0] * 128),
        2,
    )
    _raises("must be < G", _check_m_grouped_layout, layout([0] * 128 + [2] * 128), 2)

    # through the entry points: nothing is launched (d keeps its contents)
    for kind in ("nt", "nn"):
        a, a_scale, b, b_scale = m_grouped_inputs(kind, [128, 128], 256, 128)
        d = torch.full((256, 256), 777.0, dtype=dtypes.bf16, device=DEV)
        bad = layout([0] * 100 + [1] * 155 + [0])
        _raises(
            "not consecutive",
            _M_GROUPED[kind],
            a,
            a_scale,
            b,
            b_scale,
            d,
            bad,
            check_layout=True,
        )
        torch.cuda.synchronize()
        assert bool((d == 777.0).all())

    # K-grouped: the rows of the groups, each rounded up to 128, must fit R
    _check_k_grouped_layout(layout([1024, 0, 100, 28]), 1280, 10, 10**9, True)
    _check_k_grouped_layout(layout([1024, -5]), 1024, 8, 10**9, True)
    _raises(
        "a / b have R = 1024",
        _check_k_grouped_layout,
        layout([1024, 640]),
        1024,
        8,
        10**9,
        True,
    )
    _raises(
        "a / b have R = 256",
        _check_k_grouped_layout,
        layout([100, 100, 100]),
        256,
        2,
        10**9,
        True,
    )
    # no split: a group past the 32-bit offsets (split: its segments are bounded by seg_len)
    _check_k_grouped_layout(layout([383, 384]), 1024, 8, 383, True)
    _check_k_grouped_layout(layout([383, 383]), 1024, 8, 383, False)
    _raises(
        "32-bit offsets",
        _check_k_grouped_layout,
        layout([383, 384]),
        1024,
        8,
        383,
        False,
    )

    # an out-of-place fp32 split whose layout overruns R (unchecked: check_layout_traps)
    r_total, m, n = 1024, 256, 256
    a, b = rand_fp8(r_total, m), rand_fp8(r_total, n)
    a_scale, b_scale = rand_e8m0(r_total // ALIGN, m), rand_e8m0(r_total // ALIGN, n)
    d = torch.full((2, m, n), 777.0, dtype=dtypes.fp32, device=DEV)
    _raises(
        "a / b have R = 1024",
        k_grouped_fp8_blockscale_gemm_tn_contiguous,
        a,
        a_scale,
        b,
        b_scale,
        d,
        layout([1024, 640]),
        seg_len=512,
        check_layout=True,
    )
    # bf16 d cannot split: a row pitch of 4 MiB leaves 383 rows per group
    pitch, rows = 1 << 22, 512
    wide = torch.empty(rows * pitch, dtype=dtypes.fp8, device=DEV)
    a_wide = wide.as_strided((rows, m), (pitch, 1))
    b, a_scale, b_scale = rand_fp8(rows, n), rand_e8m0(4, m), rand_e8m0(4, n)
    d16 = torch.full((2, m, n), 777.0, dtype=dtypes.bf16, device=DEV)
    _raises(
        "32-bit offsets",
        k_grouped_fp8_blockscale_gemm_tn_contiguous,
        a_wide,
        a_scale,
        b,
        b_scale,
        d16,
        layout([384, 128]),
        check_layout=True,
    )
    torch.cuda.synchronize()
    assert bool((d == 777.0).all()) and bool((d16 == 777.0).all())


# A layout outside the contract traps in the plan kernel, which fails the process: every case runs
# in a child process (this file with --trap-case). The "valid" cases are the controls: the same
# launch returns when only the layout is legal.
_M_TRAP_LAYOUTS = {
    "m_valid": [0] * 100 + [-1] * 28 + [2] * 128 + [1] * 128,
    "m_id_past_g": [0] * 128 + [3] * 128 + [1] * 128,
    "m_packed_valid": [0] * 100 + [1] * 156 + [2] * 128,
    "m_resumed_after_pad": [0] * 100 + [-1] + [0] * 27 + [1] * 256,
    "m_two_runs": [0] * 128 + [1] * 128 + [0] * 128,
}
_K_TRAP_LAYOUTS = {
    "k_valid": [512, 512],
    "k_no_split_valid": [500, 512],
    "k_past_r": [1024, 640],
    "k_past_r_no_split": [600, 512],
    "k_group_past_r": [1025, 0],
    "k_group_past_r_no_split": [0, 1025],
}
_K_PACKED_TRAP_CAPACITIES = {
    "k_packed_valid": (260, 4),
    "k_packed_past_r": (259, 4),
    "k_packed_past_scales": (260, 3),
}
TRAP_CASES = [*_M_TRAP_LAYOUTS, *_K_TRAP_LAYOUTS, *_K_PACKED_TRAP_CAPACITIES]


def run_trap_case(case):
    """One unchecked launch of a trap case (the child process of check_layout_traps)."""
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if case in _M_TRAP_LAYOUTS:
        layout = torch.tensor(_M_TRAP_LAYOUTS[case], dtype=torch.int32, device=DEV)
        for kind in ("nt", "nn"):
            a, a_scale, b, b_scale = m_grouped_inputs(kind, [128] * 3, 256, 128)
            d = torch.empty(384, 256, dtype=dtypes.bf16, device=DEV)
            _M_GROUPED[kind](a, a_scale, b, b_scale, d, layout)
            torch.cuda.synchronize()
    else:
        m = n = 256
        pad = case in _K_TRAP_LAYOUTS
        if pad:
            rows, r_total, scales = _K_TRAP_LAYOUTS[case], 1024, 8
        else:
            rows = [3, 257]
            r_total, scales = _K_PACKED_TRAP_CAPACITIES[case]
        a, b = rand_fp8(r_total, m), rand_fp8(r_total, n)
        a_scale, b_scale = rand_e8m0(scales, m), rand_e8m0(scales, n)
        layout = torch.tensor(rows, dtype=torch.int32, device=DEV)
        split = "no_split" not in case
        d = torch.empty(2, m, n, dtype=_DT["fp32" if split else "bf16"], device=DEV)
        seg_len = 512 if pad else ALIGN
        k_grouped_fp8_blockscale_gemm_tn_contiguous(
            a,
            a_scale,
            b,
            b_scale,
            d,
            layout,
            pad=pad,
            seg_len=seg_len if split else None,
        )
        torch.cuda.synchronize()


def check_layout_traps():
    """Without check_layout a layout outside the contract fails the process (the plan kernel traps:
    the runtime aborts, or the next launch raises a HIP launch failure) instead of computing the
    wrong rows; a legal layout returns."""
    for case in TRAP_CASES:
        child = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--trap-case", case],
            capture_output=True,
            text=True,
            check=False,
        )
        if case.endswith("_valid"):
            assert child.returncode == 0, f"{case}: {child.stderr[-2000:]}"
            continue
        trapped = (
            "HSA_STATUS_ERROR_EXCEPTION" in child.stderr
            or "launch failure" in child.stderr
        )
        assert (
            child.returncode != 0 and trapped
        ), f"{case}: exit {child.returncode}, no trap: {child.stderr[-2000:]}"


# ---------------------------------------------------------------------------
# Perf sweep
# ---------------------------------------------------------------------------
@benchmark()
def test_m_grouped_gemm(kind, g, m_e, n, k):
    """fwd (nt / masked) and dgrad (nn): g groups of m_e rows each, d [g m_e, n] bf16."""
    rows = [m_e] * g
    a, a_scale, b, b_scale = m_grouped_inputs(kind, rows, n, k, m_e)
    if kind == "masked":
        layout, first = torch.tensor(rows, dtype=torch.int32, device=DEV), [0] * g
        d = torch.empty(g, m_e, n, dtype=dtypes.bf16, device=DEV)

        def launch(**kwargs):
            m_grouped_fp8_blockscale_gemm_nt_masked(
                a, a_scale, b, b_scale, d, layout, m_e
            )
            return d

        candidates = {"opus": launch}
    else:
        layout, first = m_layout(rows)
        d = torch.empty(a.shape[0], n, dtype=dtypes.bf16, device=DEV)

        def launch(**kwargs):
            _M_GROUPED[kind](a, a_scale, b, b_scale, d, layout, **kwargs)
            return d

        # check_layout=True verifies grouped_layout on the host (a synchronization per call)
        candidates = {
            "opus": launch,
            "opus_check": lambda: launch(check_layout=True),
        }
    ref, mag = m_grouped_expect(kind, a, a_scale, b, b_scale, rows, first)

    flops = 2 * g * m_e * n * k
    nbytes = a.numel() + b.numel() + g * m_e * n * d.element_size()
    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        d.fill_(777.0)
        out, us = run_perftest(fn)
        err, worst = check(
            ref,
            mag,
            m_grouped_valid(kind, out, rows, first),
            f"{name}: m_grouped {kind}",
        )
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
        ret[f"{name} acc err"] = worst
    return ret


@benchmark()
def test_k_grouped_gemm(dtype, g, m_e, m, n):
    """wgrad: g groups of m_e rows each, d [g, m, n]; fp32 d adds a source (the main_grad read /
    modify / write), bf16 d is written."""
    rows = [m_e] * g
    _, r_total = k_first_rows(rows)
    a, b = rand_fp8(r_total, m), rand_fp8(r_total, n)
    a_scale, b_scale = rand_e8m0(r_total // ALIGN, m), rand_e8m0(r_total // ALIGN, n)
    layout = torch.tensor(rows, dtype=torch.int32, device=DEV)
    d = torch.empty(g, m, n, dtype=_DT[dtype], device=DEV)
    c = torch.randn(g, m, n, device=DEV) if dtype == "fp32" else None
    ref, mag = k_grouped_expect(a, a_scale, b, b_scale, rows)
    if c is not None:
        ref, mag = ref + c, mag + c.abs()

    def launch(**kwargs):
        k_grouped_fp8_blockscale_gemm_tn_contiguous(
            a, a_scale, b, b_scale, d, layout, c=c, **kwargs
        )
        return d

    # check_layout=True verifies grouped_layout on the host (a synchronization per call)
    candidates = {
        "opus": launch,
        "opus_check": lambda: launch(check_layout=True),
    }
    flops = 2 * g * m_e * m * n
    nbytes = (
        a.numel()
        + b.numel()
        + d.numel() * d.element_size() * (2 if c is not None else 1)
    )
    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        d.fill_(777.0)
        out, us = run_perftest(fn)
        err, worst = check(ref, mag, out, f"{name}: k_grouped {dtype}")
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
        ret[f"{name} acc err"] = worst
    return ret


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "opus FP8 blockscale grouped GEMMs unsupported on %s; skipping",
            get_gfx_runtime(),
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="opus FP8 blockscale grouped GEMM test",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=str,
        nargs="*",
        default=["fp32", "bf16"],
        choices=["fp32", "bf16"],
        help="wgrad output dtype(s) (fwd / dgrad write bf16)",
    )
    parser.add_argument(
        "-g",
        "--groups",
        type=int,
        nargs="*",
        default=[32],
        help="number of groups (experts of one rank)",
    )
    parser.add_argument(
        "-b",
        "--batch",
        type=int,
        nargs="*",
        default=[64, 512, 2048],
        help="rows (tokens) per group, M_e",
    )
    parser.add_argument(
        "-s",
        "--mnk",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(4096, 6144), (6144, 2048)],
        help="weight shapes N,K (multiples of 256), e.g. -s 4096,6144 6144,2048",
    )
    parser.add_argument(
        "--passes",
        type=str,
        nargs="*",
        default=["fwd", "fwd_masked", "dgrad", "wgrad"],
        choices=["fwd", "fwd_masked", "dgrad", "wgrad"],
        help="which GEMMs of the layer to sweep",
    )
    parser.add_argument(
        "--trap-case", choices=TRAP_CASES, default=None, help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if args.trap_case is not None:
        run_trap_case(args.trap_case)
        return

    check_m_grouped_edges()
    check_m_grouped_masked()
    check_m_grouped_compact()
    check_broadcast_b_scale()
    check_k_grouped_edges()
    check_k_grouped_compact()
    check_k_grouped_packed_tokens()
    check_k_grouped_many_segments()
    check_repeated_launches()
    check_layout_validation()
    check_layout_traps()
    check_launcher_limits()
    check_traced()
    aiter.logger.info("opus FP8 blockscale grouped GEMM: correctness cases passed")

    sweep = list(itertools.product(args.groups, args.batch, args.mnk))
    for name, kind in (("fwd", "nt"), ("fwd_masked", "masked"), ("dgrad", "nn")):
        if name not in args.passes:
            continue
        df = []
        for g, m_e, (wn, wk) in sweep:
            n, k = (wk, wn) if kind == "nn" else (wn, wk)
            df.append(test_m_grouped_gemm(kind, g, m_e, n, k))
        aiter.logger.info(
            "opus FP8 blockscale m_grouped %s summary (markdown):\n%s",
            name,
            pd.DataFrame(df).to_markdown(index=False),
        )
    if "wgrad" in args.passes:
        for dtype in args.dtype:
            df = []
            for g, m_e, (wn, wk) in sweep:
                df.append(test_k_grouped_gemm(dtype, g, m_e, wn, wk))
            aiter.logger.info(
                "opus FP8 blockscale k_grouped wgrad %s summary (markdown):\n%s",
                dtype,
                pd.DataFrame(df).to_markdown(index=False),
            )


if __name__ == "__main__":
    main()
