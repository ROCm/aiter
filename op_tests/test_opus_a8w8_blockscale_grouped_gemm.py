# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Regression + perf sweep for the gfx950 opus FP8 blockscale grouped GEMMs.

The four DeepGEMM-interface entry points of ``aiter.ops.opus`` (the three GEMMs of a MoE
grouped linear in training) and the per-group views of the same GEMMs:

    m_grouped_fp8_blockscale_gemm_nt_contiguous   fwd    Y  = X W^T
    m_grouped_fp8_blockscale_gemm_nn_contiguous   dgrad  dX = dY W
    m_grouped_fp8_blockscale_gemm_nt_masked       fwd, [G, max_m, K] activations
    k_grouped_fp8_blockscale_gemm_tn_contiguous   wgrad  dW (+)= dY^T X
    grouped_fp8_blockscale_gemm_nt / nn / tn      one 2-D view per group, each its own shape

Every entry point computes every valid request: on the OPUS kernels where they take it, else
on its backup, one torch GEMM per group. The two paths are tested separately. ``backend="opus"``
pins a call to the kernels (it raises for a request they do not take) and
``backend="per_group"`` to the backup; without a pin, ``last_dispatch`` tells which one ran
and why. On a GPU other than gfx950 every request runs on the backup, so ``main()`` runs the
backup's cases there and the kernels' on gfx950 only.

The reference dequantizes the FP8 operands with their E8M0 block scales and multiplies group
by group in torch; it shares nothing with the kernels' tile / plan logic. The backup is held to
the rounding of d alone (it accumulates in float64, as the reference does).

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

``main()`` first runs the correctness cases the sweep does not reach and then the perf sweep,
one markdown table per pass.

On either path, pinned (the kernels on gfx950, the backup on any GPU): group sizes around the
tile boundaries with odd N / max_m / M, packed and padded rows, K tails (a K off the 128 grid,
with the scale of its partial block, the operands stored tight and with FP8 NaN after every
row), packed tokens, fp32 d with a source and in place, layout entries out of range. Every
group is compared with its reference; padding rows and the guard row and columns around d keep
their contents.

The dispatch, without a pin: K = 0, scale, operand, output and layout-tensor strides, more
groups than the plan keeps, segment and offset bounds, CPU tensors and the other fp8 encoding
run on the backup for the reason the wrapper reports, next to the closest request the kernels
take; pinned to the kernels such a request raises and writes nothing. The kernels take a K
tail, a scale with one block along a dimension however it is strided, and an operand, scale or
layout tensor that ends its device allocation on a page boundary (with a K tail too). An
invalid request is a ValueError on either path. The per-group
views: mixed (M_g, N_g) such as (1, 129), (127, 257), (257, 17) with their own K_g and R_g,
and groups of one shape as views of packed tensors.

On the kernels only (gfx950): empty groups, row counts that are not a multiple of the 256-row
tile, in-place accumulation, an explicit split, a group of 32768 segments, the plan kernels
launched back to back, no device-to-host synchronization without check_layout, the host layout
checks with check_layout=True, the plan kernels' traps on an illegal layout without it (child
processes), a broadcast weight scale, FakeTensor / meta tracing.

A weight ``W [N, K]`` gives the three GEMMs of a layer:

    fwd    M_e x N x K     a [G M_e, K], b [G, N, K]
    dgrad  M_e x K x N     a [G M_e, N], b [G, N, K] as stored
    wgrad  N x K x M_e     a [G M_e, N], b [G M_e, K], d [G, N, K]

Usage:
    python3 op_tests/test_opus_a8w8_blockscale_grouped_gemm.py
    python3 op_tests/test_opus_a8w8_blockscale_grouped_gemm.py -g 32 -b 64 512 8192 -s 4096,6144 6144,2048
    python3 op_tests/test_opus_a8w8_blockscale_grouped_gemm.py -g 112 -s 6144,3584 3584,3072 --passes wgrad -d fp32
"""

import argparse
import functools
import itertools
import os
import resource
import subprocess
import sys
import warnings

import pandas as pd
import torch

import aiter
import aiter.ops.opus.gemm_op_a8w8_blockscale_grouped as grouped_mod
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.opus import (
    grouped_fp8_blockscale_gemm_nn,
    grouped_fp8_blockscale_gemm_nt,
    grouped_fp8_blockscale_gemm_tn,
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
# The backup accumulates in float64 as the reference does: only the order of the sum differs.
BACKUP_EPS = 2.0**-40
_RTOL = {dtypes.bf16: 1e-2, dtypes.fp32: 1e-6}  # rounding of d itself
OPUS, PER_GROUP = grouped_mod.PATH_OPUS, grouped_mod.PATH_PER_GROUP
SENTINEL = -512.0  # what a test fills d with: exact in bf16 and fp32, not a result
# the e4m3 encoding the kernels of this GPU do not implement
OTHER_FP8 = (
    torch.float8_e4m3fnuz if dtypes.fp8 == torch.float8_e4m3fn else torch.float8_e4m3fn
)
_KINDS = ("nt", "nn", "masked")


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def rand_fp8(*shape, device=DEV, dtype=None):
    return torch.randn(*shape, device=device).to(dtype or dtypes.fp8)


def rand_e8m0(*shape, device=DEV):
    """E8M0 scales 2^-6 .. 2^4 (one byte, bias 127)."""
    return torch.randint(121, 132, shape, dtype=torch.uint8, device=device)


def blocks(n):
    """E8M0 scales of n elements: one per 128, the last block can be partial."""
    return -(-n // ALIGN)


def e8m0_value(scale, dtype):
    return torch.exp2(scale.view(torch.uint8).to(dtype) - 127)


def m_layout(rows, *, padded=True, device=DEV):
    """M-grouped row ids and group starts for packed or 128-row padded storage."""
    layout, first = [], []
    for g, r in enumerate(rows):
        first.append(len(layout))
        layout += [g] * r
        if padded:
            layout += [-1] * (-r % ALIGN)
    return torch.tensor(layout, dtype=torch.int32, device=device), first


def k_first_rows(rows):
    """First row of each group of a K-grouped GEMM and R (groups ALIGN-row aligned)."""
    first, off = [], 0
    for r in rows:
        first.append(off)
        off += -(-r // ALIGN) * ALIGN
    return first, off


def m_grouped_inputs(
    kind, rows, n, k, max_m=None, *, padded=True, device=DEV, fp8=None
):
    """Operands as the model stores them. a_scale is the transposed per_1x128 scale (storage
    [ceil(K/128), M]); the NN weight and its scale are the NT ones as stored, [G, N_w, K_w].
    A K that is not a multiple of 128 has one more scale, of its last partial block.
    """
    g = len(rows)
    n128, k128 = blocks(n), blocks(k)
    if kind == "masked":
        a = rand_fp8(g, max_m, k, device=device, dtype=fp8)
        a_scale = rand_e8m0(g, k128, max_m, device=device).transpose(1, 2)
    else:
        m = sum(r + (-r % ALIGN) for r in rows) if padded else sum(rows)
        a = rand_fp8(m, k, device=device, dtype=fp8)
        a_scale = rand_e8m0(k128, m, device=device).t()
    if kind == "nn":
        b = rand_fp8(g, k, n, device=device, dtype=fp8)
        b_scale = rand_e8m0(g, k128, n128, device=device)
    else:
        b = rand_fp8(g, n, k, device=device, dtype=fp8)
        b_scale = rand_e8m0(g, n128, k128, device=device)
    return a, a_scale, b, b_scale


def k_grouped_inputs(rows, m, n, *, device=DEV, fp8=None):
    """a [R, m], a_scale [R / 128, m], b [R, n], b_scale [R / 128, n] and the layout [G] of a
    K-grouped GEMM, every group in whole blocks of 128 rows (pad=True)."""
    _, r_total = k_first_rows(rows)
    a = rand_fp8(r_total, m, device=device, dtype=fp8)
    b = rand_fp8(r_total, n, device=device, dtype=fp8)
    a_scale = rand_e8m0(r_total // ALIGN, m, device=device)
    b_scale = rand_e8m0(r_total // ALIGN, n, device=device)
    layout = torch.tensor(rows, dtype=torch.int32, device=device)
    return a, a_scale, b, b_scale, layout


def by_rows(t):
    """t stored row-major in a tensor of its own (the same values). Its strides are those of a
    new tensor of its shape, a dimension of one element included."""
    return torch.empty_like(t, memory_format=torch.contiguous_format).copy_(t)


def by_columns(t):
    """t with its last two dimensions stored the other way round (the same values)."""
    return by_rows(t.transpose(-1, -2)).transpose(-1, -2)


def at_allocation_end(t):
    """t, stored as it is (row-major, or its last two dimensions the other way round), on the
    last bytes of a new device allocation that ends on a page boundary: a load that passes the
    end of t passes the end of the allocation."""
    by_cols = not t.is_contiguous()
    stored = t.transpose(-1, -2) if by_cols else t
    assert stored.is_contiguous(), (t.shape, t.stride())
    torch.cuda.empty_cache()
    cached = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    # More than every cached block, in the allocator's 2 MiB steps of a large request: it has
    # to make a new allocation of exactly this size.
    nbytes = (max(cached, 16 << 20) // (2 << 20) + 1) * (2 << 20)
    buf = torch.zeros(nbytes, dtype=torch.uint8, device=t.device)
    size = stored.numel() * stored.element_size()
    view = buf[nbytes - size :].view(stored.dtype).view(stored.shape).copy_(stored)
    end = buf.data_ptr() + nbytes
    segments = torch.cuda.memory_snapshot()
    assert end % 4096 == 0 and any(
        seg["address"] + seg["total_size"] == end for seg in segments
    ), "the view does not end a new device allocation on a page boundary"
    return view.transpose(-1, -2) if by_cols else view


def poisoned(t, cols=5, rows=0):
    """t [..., rows, cols] (the same values) in a tensor of FP8 NaN: cols of them after every
    row, and rows NaN rows after the last row of every matrix. What follows a row or a matrix
    cannot enter a product unseen: NaN times 0 is NaN."""
    *lead, r, c = t.shape
    wide = torch.full((*lead, r + rows, c + cols), float("nan"), device=t.device)
    view = wide.to(t.dtype)[..., :r, :c]
    view.copy_(t)
    return view


def every_other(t):
    """A 1-D t as every other element of a tensor twice as long (stride 2)."""
    wide = t.new_full((2 * t.numel(),), 7)
    wide[::2] = t
    return wide[::2]


def pitched(t, pitch):
    """t [rows, cols] with its rows pitch elements apart (the same values)."""
    wide = torch.empty(t.size(0) * pitch, dtype=t.dtype, device=t.device)
    rows = wide.as_strided(t.shape, (pitch, 1))
    rows.view(torch.uint8).copy_(t.view(torch.uint8))
    return rows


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
        sa = e8m0_value(sg, dtype).repeat_interleave(ALIGN, 1)
        af = ag.to(dtype) * sa[:, : ag.size(1)]  # the last block of K can be partial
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
    # the last scale block can be partial (one group given by its rows)
    r_total = a.size(0)
    sa = e8m0_value(a_scale, dtype).repeat_interleave(ALIGN, 0)[:r_total]
    sb = e8m0_value(b_scale, dtype).repeat_interleave(ALIGN, 0)[:r_total]
    af, bf = a.to(dtype) * sa, b.to(dtype) * sb
    out = torch.stack(
        [af[r0 : r0 + r].t() @ bf[r0 : r0 + r] for r, r0 in zip(rows, first)]
    )
    return out if c is None else out + c.to(dtype)


def dot_eps():
    """The accumulation error allowed for the result of the last call: DOT_EPS on the kernels,
    BACKUP_EPS on the backup (float64, as the reference)."""
    return DOT_EPS if grouped_mod.last_dispatch[0] == OPUS else BACKUP_EPS


def check(ref, mag, out, msg, eps=None):
    """Assert every element of out within rtol |ref| + eps mag of ref (eps: that of the path
    the last call ran on). Returns the mismatch fraction at the usual rtol = atol = 1e-2
    (reported, not asserted: see Tolerance) and the worst accumulation error relative to mag.
    """
    eps = dot_eps() if eps is None else eps
    ref, mag = ref.to(torch.float64), mag.to(torch.float64)
    delta = (out.to(torch.float64) - ref).abs()
    rounding = _RTOL[out.dtype] * ref.abs()
    bad = ~torch.isfinite(out) | (delta > rounding + eps * mag)
    if bad.numel() == 0:
        return 0, 0.0
    worst = float(((delta - rounding).clamp(min=0) / mag.clamp(min=1e-30)).max())
    assert not bool(bad.any()), (
        f"{msg}: {int(bad.sum())} of {bad.numel()} elements outside "
        f"rtol |ref| + {eps:.1e} sum|a_i b_i| (worst {worst:.2e} of the magnitude)"
    )
    err = checkAllclose(ref.to(dtypes.fp32), out.to(dtypes.fp32), msg=msg)
    return err, worst


def native():
    """The OPUS kernels run on this GPU."""
    return get_gfx_runtime() in SUPPORTED_GFX


def backends():
    """The paths this GPU has, each one pinned: the kernels (gfx950) and the backup."""
    return (OPUS, PER_GROUP) if native() else (PER_GROUP,)


def expect_dispatch(msg, backend=None, reason=None):
    """Assert the path the last call ran on. A pinned call ran on its backend. An automatic one
    ran on the kernels when they take the request on this GPU (reason None), else on the backup
    for reason (off gfx950: for the device, whatever the request)."""
    if backend == PER_GROUP:
        want = (PER_GROUP, "forced")
    elif backend == OPUS or (reason is None and native()):
        want = (OPUS, None)
    else:
        want = (PER_GROUP, reason if native() else "device")
    assert (
        grouped_mod.last_dispatch == want
    ), f"{msg}: ran on {grouped_mod.last_dispatch}, expected {want}"


def guarded(shape, dtype, col_pad=3, offset=0, col_step=1, device=DEV):
    """((buffer, guard mask), view): a view of shape in a SENTINEL buffer, with a guard row
    after its rows, col_pad guard columns after every row, offset guard elements before it and
    col_step - 1 guard elements after every element (a column stride of col_step).
    """
    *lead, rows, cols = shape
    full = (*lead, rows + 1, cols * col_step + col_pad)
    numel = 1
    for n in full:
        numel *= n
    flat = torch.full((offset + numel,), SENTINEL, dtype=dtype, device=device)
    guard = torch.ones_like(flat, dtype=torch.bool)

    def view(t):
        return t[offset:].view(full)[..., :rows, : cols * col_step : col_step]

    view(guard).fill_(False)
    return (flat, guard), view(flat)


def guards_intact(buf):
    flat, guard = buf
    return bool((flat[guard] == SENTINEL).all())


def m_grouped_valid(kind, d, rows, first):
    """The rows of d the reference covers, stacked group by group."""
    if kind == "masked":
        return torch.cat([d[g, :r] for g, r in enumerate(rows)])
    return torch.cat([d[r0 : r0 + r] for r, r0 in zip(rows, first)])


def m_grouped_untouched(kind, d, group, rows):
    """The rows of d outside every group still hold SENTINEL."""
    if kind == "masked":
        return all(bool((d[g, r:] == SENTINEL).all()) for g, r in enumerate(rows))
    return bool((d[group < 0] == SENTINEL).all())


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


_VIEWS = {"nt": grouped_fp8_blockscale_gemm_nt, "nn": grouped_fp8_blockscale_gemm_nn}


def run_m_grouped(kind, a, a_scale, b, b_scale, d, group, **kwargs):
    """One call of the M-grouped interface of kind; group: grouped_layout, or masked_m."""
    if kind == "masked":
        m_grouped_fp8_blockscale_gemm_nt_masked(
            a, a_scale, b, b_scale, d, group, d.shape[1], **kwargs
        )
    else:
        _M_GROUPED[kind](a, a_scale, b, b_scale, d, group, **kwargs)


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


def check_m_grouped_compact(backend=None):
    """One call mixes group boundaries and an odd N, for each M-grouped interface, on the path
    backend pins. Every group is compared; padding rows, the rows past masked_m and the guard
    row and columns around d keep their contents."""
    rows, k = _BOUNDARY_ROWS, 640
    for kind, n, padded in itertools.product(
        ("nt", "nn"), (1, 129, 257), (False, True)
    ):
        tag = f"m_grouped {kind} n={n} padded={padded} backend={backend}"
        a, a_scale, b, b_scale = m_grouped_inputs(kind, rows, n, k, padded=padded)
        layout, first = m_layout(rows, padded=padded)
        buf, d = guarded((a.size(0), n), dtypes.bf16)
        _M_GROUPED[kind](
            a, a_scale, b, b_scale, d, layout, check_layout=True, backend=backend
        )
        expect_dispatch(tag, backend)
        ref, mag = m_grouped_expect(
            kind, a, a_scale, b, b_scale, rows, first, torch.float64
        )
        check(ref, mag, m_grouped_valid(kind, d, rows, first), tag)
        assert bool((d[layout < 0] == SENTINEL).all()) and guards_intact(buf), tag

    for n, max_m in ((3, 17), (129, 257), (257, 513)):
        tag = f"m_grouped masked n={n} max_m={max_m} backend={backend}"
        sizes = [min(r, max_m) for r in rows]
        g = len(sizes)
        a, a_scale, b, b_scale = m_grouped_inputs("masked", sizes, n, k, max_m)
        mask = torch.tensor(sizes, dtype=torch.int32, device=DEV)
        buf, d = guarded((g, max_m, n), dtypes.bf16)
        m_grouped_fp8_blockscale_gemm_nt_masked(
            a, a_scale, b, b_scale, d, mask, max_m, backend=backend
        )
        expect_dispatch(tag, backend)
        ref, mag = m_grouped_expect(
            "masked", a, a_scale, b, b_scale, sizes, [0] * g, torch.float64
        )
        check(ref, mag, m_grouped_valid("masked", d, sizes, None), tag)
        for group, size in enumerate(sizes):
            assert bool((d[group, size:] == SENTINEL).all()), tag
        assert guards_intact(buf), tag


# K off the 128 grid: one to six K tiles, a last tile of 1 .. 127 columns (under, at and over
# the 16-byte vectors the operands are copied in)
_K_TAILS = (1, 15, 17, 100, 127, 129, 200, 257, 385, 641)


def check_m_grouped_k_tails(backend=None):
    """A K that is not whole blocks of 128, with the scale of its last, partial block, for each
    M-grouped interface on the path backend pins. Tight: packed rows, a and b end at column K
    of their last row. Else the groups are padded to 128 rows and FP8 NaN follows every row of
    a and b and the K rows of an NN weight: nothing after column K enters a product. Every
    group is compared; the rows of no group and the guards around d keep their contents.
    """
    rows = (1, 0, 127, 129, 257)
    for kind, n, k, tight in itertools.product(
        _KINDS, (17, 256, 257), _K_TAILS, (True, False)
    ):
        tag = f"m_grouped {kind} K tail n={n} k={k} tight={tight} backend={backend}"
        g, max_m = len(rows), max(rows) + 3
        a, a_scale, b, b_scale = m_grouped_inputs(
            kind, rows, n, k, max_m, padded=not tight
        )
        if not tight:
            a = poisoned(a)
            b = poisoned(b, 7, 2 if kind == "nn" else 0)
        if kind == "masked":
            group, first = torch.tensor(rows, dtype=torch.int32, device=DEV), [0] * g
            shape = (g, max_m, n)
        else:
            group, first = m_layout(rows, padded=not tight)
            shape = (a.size(0), n)
        buf, d = guarded(shape, dtypes.bf16)
        run_m_grouped(kind, a, a_scale, b, b_scale, d, group, backend=backend)
        expect_dispatch(tag, backend)
        ref, mag = m_grouped_expect(
            kind, a, a_scale, b, b_scale, rows, first, torch.float64
        )
        check(ref, mag, m_grouped_valid(kind, d, rows, first), tag)
        assert m_grouped_untouched(kind, d, group, rows) and guards_intact(buf), tag


def check_broadcast_b_scale():
    """One b_scale (and one b) shared by every group through expand (stride(0) == 0) gives the
    result of the same scale stored G times: a group's range of scales comes from its shape, not
    from the distance to the next group. N spans several tiles (256 and 128 wide)."""
    # max_m: a multiple of 16 (the x_scale pitch)
    rows, k, max_m = [100, 300, 256], 384, 320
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


def check_k_grouped_compact(backend=None):
    """Odd pitches in both operands and scales, including partial source and output vectors, on
    the path backend pins. Every group is compared; the guard row and columns around d keep
    their contents."""
    rows = _BOUNDARY_ROWS
    _, r_total = k_first_rows(rows)
    layout = torch.tensor(rows, dtype=torch.int32, device=DEV)
    launch = k_grouped_fp8_blockscale_gemm_tn_contiguous
    for m, n in ((1, 3), (17, 256), (129, 257), (257, 129)):
        a, b = rand_fp8(r_total, m), rand_fp8(r_total, n)
        a_scale = rand_e8m0(r_total // ALIGN, m)
        b_scale = rand_e8m0(r_total // ALIGN, n)
        ref, mag = k_grouped_expect(a, a_scale, b, b_scale, rows, torch.float64)
        tag = f"compact TN bf16 m={m} n={n} backend={backend}"
        buf, d = guarded((len(rows), m, n), dtypes.bf16)
        launch(a, a_scale, b, b_scale, d, layout, backend=backend)
        expect_dispatch(tag, backend)
        check(ref, mag, d, tag)
        assert guards_intact(buf), tag

        # Exercise both compact FP32 output and a view with guard columns. The latter
        # catches stores crossing N on rows other than the last one in each tile.
        for seg, col_pad in ((128, 0), (256, 2)):
            tag = f"compact TN fp32 m={m} n={n} seg_len={seg} backend={backend}"
            buf, d = guarded((len(rows), m, n), dtypes.fp32, col_pad=col_pad)
            # a source in a buffer of its own with the strides of d, as the kernels take it
            c = torch.randn_like(buf[0]).as_strided(d.shape, d.stride())
            launch(a, a_scale, b, b_scale, d, layout, c=c, seg_len=seg, backend=backend)
            expect_dispatch(tag, backend)
            check(ref + c, mag + c.abs(), d, tag)
            d.copy_(c)
            launch(a, a_scale, b, b_scale, d, layout, c=d, seg_len=seg, backend=backend)
            expect_dispatch(tag + " in place", backend)
            check(ref + c, mag + c.abs(), d, tag + " in place")
            assert guards_intact(buf), tag


def check_k_grouped_packed_tokens(backend=None):
    """Mixed K_g with separate operand and scale starts, including split-K, on the path backend
    pins; a layout past the scale or the operand rows is a ValueError on either."""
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
        tag = f"packed-token TN {dtype} seg_len={seg_len} backend={backend}"
        buf, d = guarded((len(rows), m, n), dtype)
        launch(
            a,
            a_scale,
            b,
            b_scale,
            d,
            layout,
            pad=False,
            seg_len=seg_len,
            backend=backend,
        )
        expect_dispatch(tag, backend)
        check(ref, mag, d, tag)
        assert guards_intact(buf), tag

    # one scale row or one operand row short of the layout: rejected, d keeps its contents
    d.fill_(SENTINEL)
    for match, short_rows, short_scales in (
        ("scale rows", 0, 1),
        ("a / b have R", 1, 0),
    ):
        _raises(
            match,
            launch,
            a[: a.size(0) - short_rows],
            a_scale[: a_scale.size(0) - short_scales],
            b[: b.size(0) - short_rows],
            b_scale[: b_scale.size(0) - short_scales],
            d,
            layout,
            pad=False,
            check_layout=True,
            backend=backend,
        )
    torch.cuda.synchronize()
    assert bool((d == SENTINEL).all()), f"a rejected layout wrote d, backend={backend}"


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


def check_layout_clamps(backend=None):
    """What a layout entry out of range counts as, the same on either path: a masked_m below 0
    is 0 rows and one above max_m is max_m; a negative K-grouped size is 0 rows; any negative
    M-grouped id is a padding row."""
    n, k, max_m = 129, 256, 77
    counts, sizes = [-3, max_m + 5, 7], [0, max_m, 7]
    g = len(sizes)
    tag = f"masked_m {counts} backend={backend}"
    a, a_scale, b, b_scale = m_grouped_inputs("masked", sizes, n, k, max_m)
    buf, d = guarded((g, max_m, n), dtypes.bf16)
    masked_m = torch.tensor(counts, dtype=torch.int32, device=DEV)
    m_grouped_fp8_blockscale_gemm_nt_masked(
        a, a_scale, b, b_scale, d, masked_m, max_m, backend=backend
    )
    expect_dispatch(tag, backend)
    ref, mag = m_grouped_expect(
        "masked", a, a_scale, b, b_scale, sizes, [0] * g, torch.float64
    )
    check(ref, mag, m_grouped_valid("masked", d, sizes, None), tag)
    assert m_grouped_untouched("masked", d, masked_m, sizes) and guards_intact(buf), tag

    rows, first = [100, 30], [0, 105]
    ids = [0] * 100 + [-7] * 5 + [1] * 30 + [-(2**31)] * 9
    layout = torch.tensor(ids, dtype=torch.int32, device=DEV)
    for kind in ("nt", "nn"):
        tag = f"m_grouped {kind} negative ids backend={backend}"
        a, a_scale, _, _ = m_grouped_inputs(kind, [len(ids)], n, k, padded=False)
        _, _, b, b_scale = m_grouped_inputs(kind, [0, 0], n, k, padded=False)
        buf, d = guarded((len(ids), n), dtypes.bf16)
        _M_GROUPED[kind](a, a_scale, b, b_scale, d, layout, backend=backend)
        expect_dispatch(tag, backend)
        ref, mag = m_grouped_expect(
            kind, a, a_scale, b, b_scale, rows, first, torch.float64
        )
        check(ref, mag, m_grouped_valid(kind, d, rows, first), tag)
        assert m_grouped_untouched(kind, d, layout, rows) and guards_intact(buf), tag

    sizes, m = [300, 0, 128], 17
    tag = f"k_grouped a negative size backend={backend}"
    a, a_scale, b, b_scale, layout = k_grouped_inputs(sizes, m, n)
    layout[1] = -5
    buf, d = guarded((len(sizes), m, n), dtypes.bf16)
    k_grouped_fp8_blockscale_gemm_tn_contiguous(
        a, a_scale, b, b_scale, d, layout, backend=backend
    )
    expect_dispatch(tag, backend)
    ref, mag = k_grouped_expect(a, a_scale, b, b_scale, sizes, torch.float64)
    check(ref, mag, d, tag)
    assert bool((d[1] == 0).all()) and guards_intact(buf), tag


def m_dispatch_case(
    tag,
    kind,
    reason,
    why,
    n=257,
    k=384,
    *,
    rows=(1, 0, 127, 129, 257),
    padded=False,
    device=DEV,
    fp8=None,
    col_step=1,
    **relaid,
):
    """One valid M-grouped request, no backend pinned. reason None: the kernels take it on
    gfx950. Else it runs on the backup for reason, and pinned to the kernels it raises a
    RuntimeError naming why and writes nothing. Either way every group equals its reference and
    the rest of d and the guards around it keep their contents. relaid: operand -> a function
    that stores it another way; col_step: the column stride of d."""
    tag = f"m_grouped {kind} {tag}"
    g, max_m = len(rows), max(rows)
    a, a_scale, b, b_scale = m_grouped_inputs(
        kind, rows, n, k, max_m, padded=padded, device=device, fp8=fp8
    )
    if kind == "masked":
        group, first = torch.tensor(rows, dtype=torch.int32, device=device), [0] * g
        shape = (g, max_m, n)
    else:
        group, first = m_layout(rows, padded=padded, device=device)
        shape = (a.size(0), n)
    t = {"a": a, "a_scale": a_scale, "b": b, "b_scale": b_scale, "group": group}
    for name, relay in relaid.items():
        t[name] = relay(t[name])
    buf, d = guarded(shape, dtypes.bf16, col_step=col_step, device=device)
    args = (kind, t["a"], t["a_scale"], t["b"], t["b_scale"], d, t["group"])
    run_m_grouped(*args)
    expect_dispatch(tag, reason=reason)
    ref, mag = m_grouped_expect(
        kind, t["a"], t["a_scale"], t["b"], t["b_scale"], rows, first, torch.float64
    )
    check(ref, mag, m_grouped_valid(kind, d, rows, first), tag)
    assert m_grouped_untouched(kind, d, t["group"], rows) and guards_intact(buf), tag
    if reason is None:
        return
    d.fill_(SENTINEL)
    _raises(
        why if native() else "(device)",
        run_m_grouped,
        *args,
        backend=OPUS,
        error=RuntimeError,
    )
    unwritten = bool((d == SENTINEL).all()) and guards_intact(buf)
    assert unwritten, f"{tag}: refused, wrote d"


def k_dispatch_case(
    tag,
    reason,
    why,
    m=129,
    n=257,
    rows=(300, 0, 1, 129),
    *,
    dtype=dtypes.bf16,
    source=None,
    seg_len=None,
    device=DEV,
    fp8=None,
    **relaid,
):
    """As m_dispatch_case, for the K-grouped interface. source: what an fp32 d adds: None, a
    c of its own "strided as d" or "contiguous", or "d" itself (in place)."""
    tag = f"k_grouped {tag}"
    a, a_scale, b, b_scale, layout = k_grouped_inputs(
        rows, m, n, device=device, fp8=fp8
    )
    t = {"a": a, "a_scale": a_scale, "b": b, "b_scale": b_scale, "layout": layout}
    for name, relay in relaid.items():
        t[name] = relay(t[name])
    buf, d = guarded((len(rows), m, n), dtype, device=device)
    c0 = None  # the values of the source, strided as d in a buffer of its own
    if source is not None:
        c0 = torch.randn_like(buf[0]).as_strided(d.shape, d.stride())
    c = {None: None, "strided as d": c0, "d": d}.get(source)
    if source == "contiguous":
        c = c0.contiguous()
    before = torch.full_like(d, SENTINEL) if source != "d" else c0

    def launch(**kwargs):
        d.copy_(before)
        k_grouped_fp8_blockscale_gemm_tn_contiguous(
            t["a"],
            t["a_scale"],
            t["b"],
            t["b_scale"],
            d,
            t["layout"],
            c=c,
            seg_len=seg_len,
            **kwargs,
        )

    launch()
    expect_dispatch(tag, reason=reason)
    ref, mag = k_grouped_expect(
        t["a"], t["a_scale"], t["b"], t["b_scale"], rows, torch.float64
    )
    if c0 is not None:
        ref, mag = ref + c0, mag + c0.abs()
    check(ref, mag, d, tag)
    assert guards_intact(buf), tag
    if reason is None:
        return
    _raises(why if native() else "(device)", launch, backend=OPUS, error=RuntimeError)
    assert torch.equal(d, before) and guards_intact(buf), f"{tag}: refused, wrote d"


def check_backup_dispatch():
    """Valid requests at the edges of what the kernels take, no backend pinned: each runs where
    the dispatch notes say, for the reason they give (off gfx950: all on the backup, for the
    device), and is compared group by group. Next to a request the kernels do not take, the
    closest one they do. A case: (name, reason or None for the kernels, their objection when
    pinned to them, what differs from the plain request)."""
    # a K that is not whole blocks of 128 is the kernels', with the scale of its partial block
    for kind, n, k in itertools.product(_KINDS, (17, 129, 257), (1, 100, 129, 200)):
        for padded in (False,) if kind == "masked" else (False, True):
            tag = f"K tail n={n} k={k} padded={padded}"
            m_dispatch_case(tag, kind, None, None, n, k, padded=padded)
    flipped = {"b": by_columns, "b_scale": by_columns}
    strided = {"group": every_other}
    m_cases = (
        # shape: no K at all, every row of a group is zeros
        ("K = 0", "shape", "no column", {"k": 0}),
        # layout: an operand, a scale, d or the group tensor stored another way
        ("row-major a_scale", "layout", "M-contiguous", {"a_scale": by_rows}),
        ("column-major a", "layout", "rows must be contiguous", {"a": by_columns}),
        ("b_scale stored unlike b", "layout", "layout of WQ", {"b_scale": by_columns}),
        ("d of column stride 2", "layout", "rows must be contiguous", {"col_step": 2}),
        ("strided group tensor", "layout", "group tensor must be contiguous", strided),
        # the weight and its scale both stored the other way are the other kernel's operands
        ("b and b_scale stored the other way", None, None, flipped),
        # a scale dimension of one block has no storage order: taken however it is strided
        ("row-major a_scale, K = 128", None, None, {"k": 128, "a_scale": by_rows}),
        ("row-major a_scale, one row", None, None, {"rows": (1,), "a_scale": by_rows}),
        ("b_scale unlike b, N = 17", None, None, {"n": 17, "b_scale": by_columns}),
        ("b_scale unlike b, K = 128", None, None, {"k": 128, "b_scale": by_columns}),
        # device
        ("CPU tensors", "device", "(device)", {"k": 200, "device": "cpu"}),
        ("the other e4m3 encoding", "device", "(device)", {"fp8": OTHER_FP8}),
    )
    for kind, (tag, reason, why, change) in itertools.product(_KINDS, m_cases):
        m_dispatch_case(tag, kind, reason, why, **change)
    # bounds: one group more than the contiguous plan kernel keeps, one row per group (masked
    # has no plan); a row pitch past the kernel's 32-bit offsets
    for kind, groups in itertools.product(_KINDS, (4096, 4097)):
        reason, why = None, None
        if kind != "masked" and groups > 4096:
            reason, why = "bounds", "(bounds)"
        tag = f"{groups} groups"
        m_dispatch_case(tag, kind, reason, why, 17, 128, rows=[1] * groups)
    for kind, pitch in itertools.product(("nt", "nn"), (1 << 22, 1 << 23)):
        reason, why = None, None
        if pitch > (2**31 - 1) // 256:
            reason, why = "bounds", "32-bit offsets"
        wide = functools.partial(pitched, pitch=pitch)
        tag = f"a row pitch of {pitch}"
        m_dispatch_case(tag, kind, reason, why, 17, 128, rows=(1, 0, 3), a=wide)
    # An operand, a scale or the group tensor that ends its device allocation on a page boundary:
    # the kernels read nothing past it (the last 16 bytes of a row of odd width, the rows of
    # the last tile below the last row, the columns of the last K tile from K on).
    for kind, name, k in itertools.product(
        _KINDS, ("a", "a_scale", "b", "b_scale", "group"), (384, 200)
    ):
        tag = f"{name} ends its device allocation, k={k}"
        m_dispatch_case(tag, kind, None, None, k=k, **{name: at_allocation_end})

    def adds(source):
        return {"dtype": dtypes.fp32, "source": source}

    scales = {"a_scale": by_columns, "b_scale": by_columns}
    in_place = {"b": by_columns, **adds("d")}
    on_cpu = {"device": "cpu", **adds("strided as d")}
    k_cases = (
        # layout: an operand, the scales, the source or grouped_layout stored another way
        ("column-major a", "layout", "row-major", {"a": by_columns}),
        ("column-major b, d += d", "layout", "row-major", in_place),
        ("column-major scales", "layout", "row-major", scales),
        ("a source strided unlike d", "layout", "strides of Y", adds("contiguous")),
        ("a source strided as d", None, None, adds("strided as d")),
        ("strided grouped_layout", "layout", "contiguous", {"layout": every_other}),
        # device
        ("CPU tensors", "device", "(device)", on_cpu),
        ("the other e4m3 encoding", "device", "(device)", {"fp8": OTHER_FP8}),
    )
    for tag, reason, why, change in k_cases:
        k_dispatch_case(tag, reason, why, **change)
    for name in ("a", "a_scale", "b", "b_scale", "layout"):
        tag = f"{name} ends its device allocation"
        k_dispatch_case(tag, None, None, **{name: at_allocation_end})
    # bounds: the segments of one group fill their 16-bit count; an unsplit group (bf16 d) of
    # more rows than 32-bit offsets reach at a row pitch of 4 MiB (383)
    for segs in (65534, 65535):
        reason, why = None, None
        if segs > 65534:
            reason, why = "bounds", "at most 65534"
        tag = f"{segs} segments"
        rows = [segs * ALIGN]
        k_dispatch_case(tag, reason, why, 1, 1, rows, seg_len=ALIGN, **adds("d"))
    wide = functools.partial(pitched, pitch=1 << 22)
    for rows in ([256, 256], [384, 128]):
        reason, why = None, None
        if max(rows) > 383:
            reason, why = "bounds", "(bounds)"
        tag = f"groups of {rows} rows 4 MiB apart"
        k_dispatch_case(tag, reason, why, 17, 257, rows, a=wide)


def check_invalid_requests():
    """An invalid request is a ValueError that names it on either path, pinned or not, and
    writes nothing; so is a layout outside the contract wherever the host reads it (the backup,
    check_layout=True)."""

    def sentinel(*shape, dtype=dtypes.bf16):
        return torch.full(shape, SENTINEL, dtype=dtype, device=DEV)

    # either path, pinned or not
    any_path = ({"backend": None}, {"backend": OPUS}, {"backend": PER_GROUP})
    # where the host reads the layout: the backup, and a launch with check_layout=True
    reads_layout = ({"backend": PER_GROUP}, {"backend": None, "check_layout": True})

    def refused(tag, match, call, d, paths=any_path):
        for kwargs in paths:
            _raises(match, call, **kwargs)
        torch.cuda.synchronize()
        assert bool((d == SENTINEL).all()), f"{tag}: a refused request wrote d"

    bf16, fp32 = dtypes.bf16, dtypes.fp32
    rows, n = (64, 0, 100), 129
    g, max_m = len(rows), max(rows)
    # K = 256 is a request of the kernels, K = 200 of the backup
    for kind, k in itertools.product(_KINDS, (256, 200)):
        a, a_scale, b, b_scale = m_grouped_inputs(kind, rows, n, k, max_m)
        if kind == "masked":
            group = torch.tensor(rows, dtype=torch.int32, device=DEV)
            shape = (g, max_m, n)
        else:
            group, shape = m_layout(rows)[0], (a.size(0), n)
        good = {"a": a, "a_scale": a_scale, "b": b, "b_scale": b_scale, "group": group}
        cases = {
            "d of another width": ("needs", {"d": sentinel(*shape[:-1], n + 1)}),
            "d of another dtype": ("d must be", {"d": sentinel(*shape, dtype=fp32)}),
            "a of another dtype": (
                "must be fp8",
                {"a": torch.zeros(a.shape, dtype=bf16, device=DEV)},
            ),
            "float scales": ("must be E8M0", {"a_scale": a_scale.to(fp32)}),
            "a_scale without the last block of K": (
                "KB = ceil(K / 128)",
                {"a_scale": a_scale[..., :1]},
            ),
            "b_scale of fewer groups": ("needs", {"b_scale": b_scale[:1]}),
            "a group tensor one entry short": ("must be int32", {"group": group[:-1]}),
            "an int64 group tensor": ("must be int32", {"group": group.long()}),
            "an expanded d": (
                "overlap",
                {"d": sentinel(1, *shape[1:]).expand(shape)},
            ),
            "b on another device": ("one device", {"b": b.cpu()}),
        }
        for tag, (match, change) in cases.items():
            r = {"d": sentinel(*shape), **good, **change}
            call = functools.partial(run_m_grouped, kind, **r)
            refused(f"m_grouped {kind} k={k} {tag}", match, call, r["d"])
        if kind == "masked":
            continue
        # a layout outside the contract: an id >= G, a group in two runs
        for match, row, group_id in (("must be < G", 5, g), ("not consecutive", -1, 0)):
            r = {"d": sentinel(*shape), **good, "group": group.clone()}
            r["group"][row] = group_id
            call = functools.partial(run_m_grouped, kind, **r)
            refused(f"m_grouped {kind} k={k} layout", match, call, r["d"], reads_layout)

    rows, m = (300, 0, 129), 17
    a, a_scale, b, b_scale, layout = k_grouped_inputs(rows, m, n)
    shape = (len(rows), m, n)
    good = {"a": a, "a_scale": a_scale, "b": b, "b_scale": b_scale}
    good["grouped_layout"] = layout
    cases = {
        "a source for bf16 d": (
            "c needs fp32 d",
            {"d": sentinel(*shape), "c": torch.zeros(shape, device=DEV)},
        ),
        "a source of another width": (
            "c needs fp32 d",
            {"c": torch.zeros(len(rows), m, n + 1, device=DEV)},
        ),
        "a split that is not whole blocks": ("seg_len = 100", {"seg_len": 100}),
        "a split of bf16 d": ("seg_len = 128", {"d": sentinel(*shape), "seg_len": 128}),
        "pad=True without whole blocks of rows": (
            "pad=True needs R",
            {"a": a[:-1], "b": b[:-1]},
        ),
        "d of another width": (
            "needs",
            {"d": sentinel(len(rows), m, n + 1, dtype=fp32)},
        ),
        "d of another dtype": ("d must be", {"d": sentinel(*shape, dtype=dtypes.fp16)}),
        "a of another dtype": (
            "must be fp8",
            {"a": torch.zeros(a.shape, dtype=bf16, device=DEV)},
        ),
        "a layout one entry short": ("must be int32", {"grouped_layout": layout[:-1]}),
        "an int64 layout": ("must be int32", {"grouped_layout": layout.long()}),
        "an expanded d": (
            "overlap",
            {"d": sentinel(1, m, n, dtype=fp32).expand(shape)},
        ),
        "b on another device": ("one device", {"b": b.cpu()}),
    }
    launch = k_grouped_fp8_blockscale_gemm_tn_contiguous
    for tag, (match, change) in cases.items():
        r = {"d": sentinel(*shape, dtype=fp32), **good, **change}
        refused(f"k_grouped {tag}", match, functools.partial(launch, **r), r["d"])
    # a layout past the rows of a / b
    r = {"d": sentinel(*shape, dtype=fp32), **good}
    r["grouped_layout"] = torch.tensor([300, 0, 300], dtype=torch.int32, device=DEV)
    call = functools.partial(launch, **r)
    refused("k_grouped layout", "a / b have R", call, r["d"], reads_layout)

    # a backend these entry points do not have
    unknown = ({"backend": "native"},)
    r = {"d": sentinel(*shape, dtype=fp32), **good}
    call = functools.partial(launch, **r)
    refused("k_grouped backend", "backend must be", call, r["d"], unknown)
    for kind in _KINDS:
        a, a_scale, b, b_scale = m_grouped_inputs(kind, rows, n, 128, max(rows))
        if kind == "masked":
            group = torch.tensor(rows, dtype=torch.int32, device=DEV)
            d = sentinel(len(rows), max(rows), n)
        else:
            group, d = m_layout(rows)[0], sentinel(a.size(0), n)
        call = functools.partial(run_m_grouped, kind, a, a_scale, b, b_scale, d, group)
        refused(f"m_grouped {kind} backend", "backend must be", call, d, unknown)


def check_grouped_views():
    """The per-group views: groups with their own (M_g, N_g), K_g (tails with their scale) and
    R_g are one call. Every group is compared with its reference and the guards around every
    d[g] keep their contents; groups of one shape given as views of packed tensors give what the
    shared-width interfaces give; views that do not match are a ValueError that writes nothing.
    """
    bf16, fp32 = dtypes.bf16, dtypes.fp32
    mixed = (PER_GROUP, "shape")
    shapes = ((1, 129), (127, 257), (257, 17), (0, 33))  # (M_g, N_g)
    whole_blocks, tails = (128,) * len(shapes), (100, 384, 129, 1)  # K_g
    for kind, ks in itertools.product(_VIEWS, (whole_blocks, tails)):
        tag = f"views {kind} K_g={ks}"
        # one group each: a [M_g, K_g], b [1, N_g, K_g] (nn: [1, K_g, N_g]) and their scales
        groups = [
            m_grouped_inputs(kind, [m], n, k, padded=False)
            for (m, n), k in zip(shapes, ks)
        ]
        a, a_scale, b, b_scale = zip(*groups)
        bufs, d = zip(*(guarded(shape, bf16) for shape in shapes))
        _VIEWS[kind](a, a_scale, [w[0] for w in b], [s[0] for s in b_scale], d)
        assert grouped_mod.last_dispatch == mixed, (tag, grouped_mod.last_dispatch)
        for i, (rows, _) in enumerate(shapes):
            ref, mag = m_grouped_expect(
                kind, a[i], a_scale[i], b[i], b_scale[i], [rows], [0], torch.float64
            )
            check(ref, mag, d[i], f"{tag} group {i}")
            assert guards_intact(bufs[i]), f"{tag} group {i}"

    # weight gradient: a[g] [R_g, M_g], b[g] [R_g, N_g], the scales [ceil(R_g / 128), ...]
    shapes = ((1, 129), (127, 257), (257, 17), (3, 5))  # (M_g, N_g)
    k_rows = (5, 0, 300, 128)  # R_g
    groups, expect = [], []
    for r, (m, n) in zip(k_rows, shapes):
        # whole blocks of rows: cut to R_g
        x, sx, w, sw, _ = k_grouped_inputs([r], m, n)
        groups.append((x[:r], sx, w[:r], sw))
        ref, mag = k_grouped_expect(*groups[-1], [r], torch.float64)
        expect.append((ref[0], mag[0]))
    a, a_scale, b, b_scale = zip(*groups)
    for dtype, source in ((bf16, None), (fp32, None), (fp32, "c"), (fp32, "d")):
        tag = f"views tn {dtype} source={source}"
        bufs, d = zip(*(guarded(shape, dtype) for shape in shapes))
        c0 = [torch.randn(shape, device=DEV) for shape in shapes]
        if source == "d":
            for y, src in zip(d, c0):
                y.copy_(src)
        c = {None: None, "c": c0, "d": d}[source]
        grouped_fp8_blockscale_gemm_tn(a, a_scale, b, b_scale, d, c)
        assert grouped_mod.last_dispatch == mixed, (tag, grouped_mod.last_dispatch)
        for i, (ref, mag) in enumerate(expect):
            if source is not None:
                ref, mag = ref + c0[i], mag + c0[i].abs()
            check(ref, mag, d[i], f"{tag} group {i}")
            assert guards_intact(bufs[i]), f"{tag} group {i}"

    # Groups of one shape, as views of the packed tensors of the shared-width interfaces: one
    # GEMM per group as well, with their result.
    packed = (PER_GROUP, "layout")
    rows, n, k = (1, 127, 0, 257, 129), 129, 384
    for kind, views in _VIEWS.items():
        tag = f"views {kind} of packed rows"
        a, a_scale, b, b_scale = m_grouped_inputs(kind, rows, n, k, padded=False)
        layout, first = m_layout(rows, padded=False)
        runs = [slice(r0, r0 + r) for r, r0 in zip(rows, first)]
        buf, d = guarded((a.size(0), n), bf16)
        views(
            [a[run] for run in runs],
            [a_scale[run] for run in runs],
            list(b),
            list(b_scale),
            [d[run] for run in runs],
        )
        assert grouped_mod.last_dispatch == packed, (tag, grouped_mod.last_dispatch)
        ref, mag = m_grouped_expect(
            kind, a, a_scale, b, b_scale, rows, first, torch.float64
        )
        check(ref, mag, d, tag)
        assert guards_intact(buf), tag
        shared = torch.empty_like(d)
        _M_GROUPED[kind](a, a_scale, b, b_scale, shared, layout, backend=PER_GROUP)
        assert torch.equal(d, shared), f"{tag}: not the result of the shared-width call"

    # packed tokens: the rows of a group follow the ones before it, the scale blocks likewise
    m = 17
    a, a_scale, b, b_scale, layout = k_grouped_inputs(rows, m, n)
    first, _ = k_first_rows(rows)
    ref, mag = k_grouped_expect(a, a_scale, b, b_scale, rows, torch.float64)
    a, b = (
        torch.cat(
            [x[r0 : r0 + r].view(torch.uint8) for r, r0 in zip(rows, first)]
        ).view(x.dtype)
        for x in (a, b)
    )
    runs, scale_runs, row0, scale0 = [], [], 0, 0
    for r in rows:
        runs.append(slice(row0, row0 + r))
        scale_runs.append(slice(scale0, scale0 + blocks(r)))
        row0, scale0 = row0 + r, scale0 + blocks(r)
    buf, d = guarded((len(rows), m, n), fp32)
    grouped_fp8_blockscale_gemm_tn(
        [a[run] for run in runs],
        [a_scale[run] for run in scale_runs],
        [b[run] for run in runs],
        [b_scale[run] for run in scale_runs],
        list(d),
    )
    assert grouped_mod.last_dispatch == packed, grouped_mod.last_dispatch
    check(ref, mag, d, "views tn of packed tokens")
    assert guards_intact(buf)
    shared = torch.empty_like(d)
    k_grouped_fp8_blockscale_gemm_tn_contiguous(
        a, a_scale, b, b_scale, shared, layout, pad=False, backend=PER_GROUP
    )
    assert torch.equal(d, shared), "views tn: not the result of the shared-shape call"

    # views that do not match: nothing is written, the groups before the bad one included
    a, a_scale, b, b_scale = m_grouped_inputs("nt", rows, n, k, padded=False)
    first = m_layout(rows, padded=False)[1]
    runs = [slice(r0, r0 + r) for r, r0 in zip(rows, first)]
    d = torch.full((a.size(0), n), SENTINEL, dtype=bf16, device=DEV)
    good = {
        "a": [a[run] for run in runs],
        "a_scale": [a_scale[run] for run in runs],
        "b": list(b),
        "b_scale": list(b_scale),
        "d": [d[run] for run in runs],
    }
    last = len(rows) - 1
    whole = {"a": [a], "a_scale": [a_scale], "b": [b], "b_scale": [b_scale], "d": [d]}
    narrow_d = [*good["d"][:-1], d[runs[-1], :-1]]
    short_scale = [*good["a_scale"][:-1], a_scale[runs[-1], :1]]
    for match, change in (
        ("one view per group", {"b": good["b"][:-1]}),
        ("must be 2-D", whole),
        (f"group {last} needs", {"d": narrow_d}),
        (f"group {last} needs", {"a_scale": short_scale}),
        ("d must be", {"d": [y.to(fp32) for y in good["d"]]}),
        ("overlap", {"d": [*good["d"][:-1], d[:1].expand(rows[-1], n)]}),
    ):
        _raises(match, grouped_fp8_blockscale_gemm_nt, **{**good, **change})
    x, sx, w, sw, _ = k_grouped_inputs([ALIGN], 3, 4)
    tn = ([x], [sx], [w], [sw], [d[:3, :4]], [torch.zeros(3, 4, device=DEV)])
    _raises("c needs fp32 d", grouped_fp8_blockscale_gemm_tn, *tn)
    torch.cuda.synchronize()
    assert bool((d == SENTINEL).all()), "views that do not match wrote d"


def check_no_host_sync():
    """The kernels' path is chosen and launched from host facts alone. With torch's sync debug
    mode on (a device-to-host copy or .item() raises) every interface launches without
    check_layout; check_layout=True, which reads the layout back, raises."""
    rows, n, k, m = (100, 0, 300), 129, 256, 17
    max_m = max(rows)
    calls = {}
    for kind in _KINDS:
        a, a_scale, b, b_scale = m_grouped_inputs(kind, rows, n, k, max_m)
        if kind == "masked":
            group, first = torch.tensor(rows, dtype=torch.int32, device=DEV), None
            d = torch.full(
                (len(rows), max_m, n), SENTINEL, dtype=dtypes.bf16, device=DEV
            )
        else:
            group, first = m_layout(rows)
            d = torch.full((a.size(0), n), SENTINEL, dtype=dtypes.bf16, device=DEV)
        args = (kind, a, a_scale, b, b_scale, d, group)
        ref, mag = m_grouped_expect(
            kind, a, a_scale, b, b_scale, rows, first or [0] * len(rows), torch.float64
        )
        calls[kind] = (functools.partial(run_m_grouped, *args), ref, mag, d, first)
    a, a_scale, b, b_scale, layout = k_grouped_inputs(rows, m, n)
    c = torch.randn(len(rows), m, n, device=DEV)
    d = torch.full_like(c, SENTINEL)
    ref, mag = k_grouped_expect(a, a_scale, b, b_scale, rows, torch.float64)
    calls["tn"] = (
        functools.partial(
            k_grouped_fp8_blockscale_gemm_tn_contiguous,
            a,
            a_scale,
            b,
            b_scale,
            d,
            layout,
            c=c,
        ),
        ref + c,
        mag + c.abs(),
        d,
        None,
    )
    torch.cuda.synchronize()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # "a prototype feature"
        torch.cuda.set_sync_debug_mode("error")
    try:
        for kind, (launch, *_) in calls.items():
            launch()
            expect_dispatch(f"{kind} without a host sync")
        for kind in ("nt", "nn", "tn"):
            _raises(
                "synchronizing", calls[kind][0], check_layout=True, error=RuntimeError
            )
    finally:
        torch.cuda.set_sync_debug_mode("default")
    for kind, (_, ref, mag, d, first) in calls.items():
        out = d if kind == "tn" else m_grouped_valid(kind, d, rows, first)
        check(ref, mag, out, f"{kind} without a host sync", eps=DOT_EPS)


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
        masked = (
            fp8(g, m, k),
            u8(g, k // ALIGN, m).transpose(1, 2),
            fp8(g, n, k),
            u8(g, n // ALIGN, k // ALIGN),
            out(g, m, n),
            i32(g),
            m,
        )
        m_grouped_fp8_blockscale_gemm_nt_masked(*masked)
        # the backup reads the layout on the host: a trace cannot hold it
        _raises(
            "cannot be traced",
            m_grouped_fp8_blockscale_gemm_nt_masked,
            *masked,
            backend=PER_GROUP,
            error=RuntimeError,
        )
        # the per-group views are torch operations: groups of their own shapes, a K tail
        shapes = ((3, 129, 100), (0, 17, 128))  # (M_g, N_g, K_g)
        grouped_fp8_blockscale_gemm_nt(
            [fp8(mg, kg) for mg, _, kg in shapes],
            [u8(blocks(kg), mg).t() for mg, _, kg in shapes],
            [fp8(ng, kg) for _, ng, kg in shapes],
            [u8(blocks(ng), blocks(kg)) for _, ng, kg in shapes],
            [out(mg, ng) for mg, ng, _ in shapes],
        )
        grouped_fp8_blockscale_gemm_nn(
            [fp8(mg, kg) for mg, _, kg in shapes],
            [u8(blocks(kg), mg).t() for mg, _, kg in shapes],
            [fp8(kg, ng) for _, ng, kg in shapes],
            [u8(blocks(kg), blocks(ng)) for _, ng, kg in shapes],
            [out(mg, ng) for mg, ng, _ in shapes],
        )
        for dtype in (dtypes.bf16, dtypes.fp32):
            grouped_fp8_blockscale_gemm_tn(
                [fp8(rg, mg) for mg, _, rg in shapes],
                [u8(blocks(rg), mg) for mg, _, rg in shapes],
                [fp8(rg, ng) for _, ng, rg in shapes],
                [u8(blocks(rg), ng) for _, ng, rg in shapes],
                [out(mg, ng, dtype=dtype) for mg, ng, _ in shapes],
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
    _check_k_grouped_layout(layout([1024, 0, 100, 28]), 1280, 10)
    _check_k_grouped_layout(layout([1024, -5]), 1024, 8)
    _raises(
        "a / b have R = 1024", _check_k_grouped_layout, layout([1024, 640]), 1024, 8
    )
    _raises(
        "a / b have R = 256", _check_k_grouped_layout, layout([100, 100, 100]), 256, 2
    )
    # packed tokens (pad=False): the rows as they are, the scale rows in whole blocks
    _check_k_grouped_layout(layout([3, 257]), 260, 4, False)
    _raises(
        "a / b have R = 259", _check_k_grouped_layout, layout([3, 257]), 259, 4, False
    )
    _raises("scale rows", _check_k_grouped_layout, layout([3, 257]), 260, 3, False)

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
    torch.cuda.synchronize()
    assert bool((d == 777.0).all())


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
        expect_dispatch(f"{name}: m_grouped {kind}")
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
        expect_dispatch(f"{name}: k_grouped {dtype}")
        err, worst = check(ref, mag, out, f"{name}: k_grouped {dtype}")
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
        ret[f"{name} acc err"] = worst
    return ret


def main():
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
        help="weight shapes N,K, of any size (4096,6200: a K tail in fwd), e.g. -s 4096,6144 6144,2048",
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

    # Either path, pinned: the kernels where this GPU has them, and the backup.
    for backend in backends():
        check_m_grouped_compact(backend)
        check_m_grouped_k_tails(backend)
        check_k_grouped_compact(backend)
        check_k_grouped_packed_tokens(backend)
        check_layout_clamps(backend)
        aiter.logger.info(
            "opus FP8 blockscale grouped GEMM: backend=%s passed", backend
        )
    # The dispatch between them without a pin, the requests neither takes, the views.
    check_backup_dispatch()
    check_invalid_requests()
    check_grouped_views()
    aiter.logger.info(
        "opus FP8 blockscale grouped GEMM: dispatch, invalid requests and views passed"
    )
    if not native():
        # arch gate: the kernels (their cases and the perf sweep) are gfx950 only
        aiter.logger.warning(
            "the opus FP8 blockscale grouped kernels are gfx950 only: on %s every request "
            "runs on the per-group backup, which passed; the kernels' cases are skipped",
            get_gfx_runtime(),
        )
        return

    check_m_grouped_edges()
    check_m_grouped_masked()
    check_broadcast_b_scale()
    check_k_grouped_edges()
    check_k_grouped_many_segments()
    check_repeated_launches()
    check_no_host_sync()
    check_layout_validation()
    check_layout_traps()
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
