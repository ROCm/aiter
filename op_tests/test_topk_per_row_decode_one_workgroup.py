# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""One-workgroup FlyDSL decode TopK: `finite_only` and the `compact` long-row path.

`finite_only` never selects a nonfinite column (NaN, +inf, -inf), so a row with
fewer than k finite scores returns those in column order, then -1. `compact` keeps
the first-threshold candidates of a long row in LDS and finishes from them.

    python op_tests/test_topk_per_row_decode_one_workgroup.py
    python op_tests/test_topk_per_row_decode_one_workgroup.py --regressions finite-only-bench

The regressions run by default (CI runs `python3 <file>`). The benchmark sweeps
(`*-bench`) run only when named with --regressions.
"""

import argparse
import functools
import itertools

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops import topk
from aiter.ops.flydsl.kernels.kernels_common import get_warp_size
from aiter.ops.flydsl.kernels.topk.topk_launch import run_topk_launcher
from aiter.ops.flydsl.kernels.topk.topk_per_row_decode_persistent import (
    _COMPACT_LIMIT,
    _COMPACT_MIN_ROW,
    build_topk_per_row_decode_one_workgroup_module,
)
from aiter.ops.flydsl.topk import topk_per_row as flydsl_decode_host
from aiter.ops.flydsl.topk.topk_per_row import _ONE_WORKGROUP_MAX_ROW_WIDTH
from aiter.ops.topk import _FLYDSL_TOPK_DECODE_GATES
from aiter.test_common import benchmark, checkAllclose, run_perftest
from op_tests.test_topk_per_row import pack_rows, stable_reference


def _needs_flydsl_decode(tag):
    """Skip a no-argument check on an arch the FlyDSL decode gate does not serve."""

    def decorate(check):
        @functools.wraps(check)
        def guarded():
            if get_gfx_runtime() not in _FLYDSL_TOPK_DECODE_GATES:
                print(f"[{tag}] FlyDSL decode not served here; skipping")
                return
            check()

        return guarded

    return decorate


def _decode(logits, indices, k, *, next_n=1, seq_lens=None, **kwargs):
    """flydsl_top_k_per_row_decode with the arguments every call here shares:
    one output row per logits row, and the strides read from `logits` (a packed
    buffer viewed with stride0 0 carries its own). `kwargs` are its remaining
    arguments: values, row_starts, plane_width, arch, finite_only."""
    return flydsl_decode_host.flydsl_top_k_per_row_decode(
        logits,
        next_n,
        seq_lens,
        indices,
        indices.shape[0],
        logits.stride(0),
        logits.stride(1),
        k,
        **kwargs,
    )


def _launch_fn(launcher, row_ends, width):
    """`launcher`, a one-workgroup build, over full rows ending at `row_ends`, as
    run(logits, indices, values) -> (indices, values) for run_perftest. A build
    that is not packed reads no row starts, so the ends stand in for them."""

    def run(logits, indices, values):
        run_topk_launcher(
            launcher,
            logits,
            row_ends,
            row_ends,
            indices,
            logits if values is None else values,
            width,
            1,
            int(logits.stride(0)),
            indices.shape[0],
            torch.cuda.current_stream(),
        )
        return indices, values

    return run


class _F32Bits(int):
    """A float32 bit pattern that must reach the device unchanged.

    A Python float is a double, and float32 to double quiets a signalling NaN,
    so these are written through an int32 view of the tensor, never as floats.
    """


def _f32_from_bits(patterns):
    """A float32 CUDA tensor holding exactly these bit patterns, checked on the
    device. Built through an int32 view; see `_F32Bits`."""
    signed = [p - 2**32 if p >= 2**31 else p for p in patterns]
    out = torch.tensor(signed, dtype=torch.int32, device="cuda").view(torch.float32)
    got = [b & 0xFFFFFFFF for b in out.view(torch.int32).tolist()]
    if got != list(patterns):
        raise AssertionError(
            f"device bits {[hex(g) for g in got]} "
            f"!= intended {[hex(p) for p in patterns]}"
        )
    return out


def _f32_row_with_bits(row):
    """Build a [1, n] float32 CUDA tensor, writing `_F32Bits` entries bit-exact."""
    exact = [i for i, v in enumerate(row) if isinstance(v, _F32Bits)]
    logits = torch.tensor(
        [[0.0 if isinstance(v, _F32Bits) else v for v in row]],
        dtype=torch.float32,
        device="cuda",
    )
    if exact:
        patterns = _f32_from_bits([int(row[i]) for i in exact])
        logits.view(torch.int32)[0, exact] = patterns.view(torch.int32)
    return logits


@_needs_flydsl_decode("finite-only")
def test_flydsl_decode_finite_only_drops_nonfinite():
    """finite_only keeps torch.isfinite columns. NaN and +inf stay unselected.

    The short row has one finite score, so the pack path writes that column
    and pads with -1, including when k covers the whole row. The ranked row
    has at least k finite scores, so the radix returns those and not the
    nonfinites. finite_only=False still ranks NaN above +inf.
    """
    torch.set_default_device("cuda:0")
    pos_inf = float("inf")
    neg_inf = float("-inf")
    qnan = _F32Bits(0x7FC00000)
    nnan = _F32Bits(0xFFC00000)
    snan = _F32Bits(0x7F800001)

    def run(row, k, finite_only):
        logits = _f32_row_with_bits(row)
        indices = torch.empty(1, k, dtype=torch.int32, device="cuda")
        _decode(logits, indices, k, finite_only=finite_only)
        torch.cuda.synchronize()
        return indices[0].tolist()

    short = [pos_inf, qnan, 1.0, neg_inf, nnan, snan, neg_inf, neg_inf]
    ranked = [pos_inf, 4.0, qnan, 3.0, nnan, 2.0, neg_inf, 1.0]
    # (label, row, k, finite_only, expected). The default order uses k=1 so the
    # winner is the single selected column: at k=2 both specials are above the
    # cutoff and the scatter writes them in column order.
    cases = (
        ("short finite_only k=2", short, 2, True, [2, -1]),
        ("short finite_only k=8", short, 8, True, [2] + [-1] * 7),
        ("ranked finite_only k=2", ranked, 2, True, [1, 3]),
        ("ranked finite_only k=4", ranked, 4, True, [1, 3, 5, 7]),
        ("default: quiet NaN above +inf", [pos_inf, qnan, 1.0, neg_inf], 1, False, [1]),
        (
            "default: negative NaN above +inf",
            [nnan, pos_inf, 1.0, neg_inf],
            1,
            False,
            [0],
        ),
        (
            "finite_only k=1 kept a nonfinite",
            [pos_inf, qnan, 1.0, neg_inf],
            1,
            True,
            [2],
        ),
    )
    for label, row, k, finite_only, want in cases:
        got = run(row, k, finite_only)
        if got != want:
            raise AssertionError(f"{label}: got {got}, expected {want}")
    print("[finite-only] PASS")


def _nonfinite_cycle(cols):
    """NaN of three bit patterns, +inf and -inf, chosen by column.

    Built from int32 bit patterns, never Python floats: a float is a double, and
    float32 to double quiets the signalling NaN.
    """
    patterns = (0x7FC00000, 0xFFC00000, 0x7F800001, 0x7F800000, 0xFF800000)
    return _f32_from_bits(patterns)[cols % 5]


def _live_with_finite_count(length, n_finite, generator):
    """A live row of `length` columns with exactly n_finite finite scores.

    The finite scores are distinct (negative ones included, so they still beat
    -inf) and below 1e4. They sit at random columns. Every other column is NaN
    of three bit patterns, +inf or -inf.
    """
    if n_finite > length:
        raise AssertionError(f"{n_finite} finites do not fit in row {length}")
    order = torch.randperm(length, device="cuda", generator=generator)
    finite = torch.zeros(length, dtype=torch.bool, device="cuda")
    finite[order[:n_finite]] = True
    scores = torch.randperm(length, device="cuda", generator=generator)
    scores = scores.to(torch.float32) * 0.25 - 50.0
    return torch.where(
        finite, scores, _nonfinite_cycle(torch.arange(length, device="cuda"))
    )


def _finite_reference(live, top_k):
    """finite_only's expected output for one live row: indices, values, finite count.

    Fewer than k finite scores: those columns in column order, then -1 and -inf.
    Otherwise torch.topk on the row with nonfinites at -inf, whose order is not
    the kernel's, so those are compared as sets.
    """
    finite = torch.isfinite(live)
    cols = finite.nonzero(as_tuple=False).flatten()
    n = int(cols.numel())
    if n < top_k:
        indices = torch.full((top_k,), -1, dtype=torch.int32, device=live.device)
        values = torch.full((top_k,), float("-inf"), device=live.device)
        indices[:n] = cols.to(torch.int32)
        values[:n] = live[cols]
        return indices, values, n
    ranked = torch.where(finite, live, torch.full_like(live, float("-inf")))
    values, indices = ranked.topk(top_k)
    return indices.to(torch.int32), values, n


def _check_finite_only_row(name, got, live, top_k):
    """got is one row of indices. live is the row's live prefix.

    Returns the finite count.
    """
    want, _, n = _finite_reference(live, top_k)
    got, want = got.tolist(), want.tolist()
    if n < top_k:
        if got != want:
            raise AssertionError(
                f"{name}: {n} finites, k {top_k}, expected {want[:12]}, "
                f"got {got[:12]}"
            )
    elif sorted(got) != sorted(want):
        raise AssertionError(
            f"{name}: {n} finites, k {top_k}, selected set differs: "
            f"missing {sorted(set(want) - set(got))[:8]}, "
            f"extra {sorted(set(got) - set(want))[:8]}"
        )
    return n


def _assert_straddles(label, counts, top_k):
    """The rows' finite counts must fall on both sides of k, or the check would
    exercise only one of the pack and select paths."""
    if not (min(counts) < top_k < max(counts)):
        raise AssertionError(f"{label} rows do not straddle k {top_k}: {counts}")


@_needs_flydsl_decode("finite-only-errors")
def test_flydsl_decode_finite_only_errors():
    """finite_only is rejected where the one-workgroup kernel cannot serve it.

    A row wider than _ONE_WORKGROUP_MAX_ROW_WIDTH, from the logits' width or
    from plane_width, and the adaptive backend each raise ValueError naming
    finite_only. Both are checked before any kernel is built and before the
    empty-batch return, so a zero-row call raises too. The support predicate
    refuses the wide rows up front, judged by plane_width as the wrapper does
    and not by the buffer's width.
    """
    top_k = 512
    limit = _ONE_WORKGROUP_MAX_ROW_WIDTH
    rows, width = 2, limit + 1

    def expect_value_error(label, call):
        try:
            call()
        except ValueError as err:
            if "finite_only" not in str(err):
                raise AssertionError(f"{label}: message lacks finite_only: {err}")
            return
        raise AssertionError(f"{label}: expected ValueError, none raised")

    def lens(n):
        return torch.full((rows,), n, dtype=torch.int32, device="cuda")

    def starts(*columns):
        return torch.tensor(columns, dtype=torch.int32, device="cuda")

    def packed(buffer_width):
        """One flat buffer viewed as every row starting at column 0 (stride0 0)."""
        flat = torch.zeros(buffer_width, device="cuda")
        return flat.as_strided((rows, buffer_width), (0, 1))

    indices = torch.empty(rows, top_k, dtype=torch.int32, device="cuda")

    def decode_backend(logits, seq_lens, out, *, backend, finite_only):
        """_decode_with_backend by keyword, so a renamed argument fails here by name."""
        flydsl_decode_host._decode_with_backend(
            logits=logits,
            next_n=1,
            seq_lens=seq_lens,
            indices=out,
            num_rows=logits.shape[0],
            stride0=logits.stride(0),
            stride1=logits.stride(1),
            k=top_k,
            stable=False,
            values=None,
            backend=backend,
            max_row_len=logits.shape[1],
            finite_only=finite_only,
        )

    narrow = torch.zeros(rows, 4096, device="cuda")
    expect_value_error(
        "adaptive backend",
        lambda: decode_backend(
            narrow, lens(4096), indices, backend=topk.BACKEND_ADAPTIVE, finite_only=True
        ),
    )
    # An empty batch returns before any kernel is built. The finite_only
    # rejections are checked before that return, so neither is skipped.
    empty = torch.zeros(0, 4096, device="cuda")
    empty_wide = torch.zeros(0, width, device="cuda")
    empty_out = torch.empty(0, top_k, dtype=torch.int32, device="cuda")
    no_lens = torch.empty(0, dtype=torch.int32, device="cuda")
    expect_value_error(
        "empty adaptive",
        lambda: decode_backend(
            empty, no_lens, empty_out, backend=topk.BACKEND_ADAPTIVE, finite_only=True
        ),
    )
    expect_value_error(
        "empty wide row",
        lambda: _decode(
            empty_wide, empty_out, top_k, seq_lens=no_lens, finite_only=True
        ),
    )

    # The support predicate answers for the same row width the wrapper uses, which
    # is plane_width for packed rows. Where the buffer's width and the plane's
    # disagree, in both directions below, a predicate that read the buffer would
    # be wrong. Per case: the predicate's answer, and what the wrapper then does.
    wide = torch.zeros(rows, width, device="cuda")
    cases = (
        # label, view, seq_lens, row_starts, plane_width, finite_only, supported, outcome
        ("wide row", wide, lens(width), None, None, True, False, "raises"),
        # A packed buffer is narrow, so the plane's width alone makes the row wide.
        (
            "wide plane",
            packed(4 * width),
            lens(width),
            starts(0, width),
            width,
            True,
            False,
            "raises",
        ),
        (
            "wide row without finite_only",
            wide,
            lens(width),
            None,
            None,
            False,
            True,
            None,
        ),
        # A narrow buffer holding a plane wider than the limit: the buffer's width
        # alone says supported, and the wrapper raises.
        (
            "narrow buffer, wide plane",
            packed(4096),
            lens(4096),
            starts(0, 0),
            limit + 1,
            True,
            False,
            "raises",
        ),
        (
            "plane at the limit",
            packed(4096),
            lens(4096),
            starts(0, 0),
            limit,
            True,
            True,
            None,
        ),
        (
            "wide plane without finite_only",
            packed(4096),
            lens(4096),
            starts(0, 0),
            limit + 1,
            False,
            True,
            None,
        ),
        # A wide buffer of narrow rows: the buffer's width says unsupported, and the
        # wrapper serves it.
        (
            "wide buffer, narrow plane",
            packed(4 * limit),
            lens(4096),
            starts(0, 4096),
            4096,
            True,
            True,
            "runs",
        ),
    )
    for (
        label,
        view,
        view_lens,
        row_starts,
        plane,
        finite_only,
        supported,
        outcome,
    ) in cases:
        got = flydsl_decode_host.is_flydsl_top_k_per_row_decode_supported(
            view,
            1,
            view_lens,
            indices,
            rows,
            view.stride(0),
            view.stride(1),
            top_k,
            finite_only=finite_only,
            plane_width=plane,
        )
        if got != supported:
            raise AssertionError(
                f"{label}: predicate returned {got}, expected {supported}"
            )
        call = functools.partial(
            _decode,
            view,
            indices,
            top_k,
            seq_lens=view_lens,
            row_starts=row_starts,
            plane_width=plane,
            finite_only=finite_only,
        )
        if outcome == "raises":
            expect_value_error(label, call)
        elif outcome == "runs":
            call()
    torch.cuda.synchronize()
    print("[finite-only-errors] PASS")


@_needs_flydsl_decode("finite-only-packed")
def test_flydsl_decode_finite_only_packed():
    """finite_only on rows read from a flat buffer through row_starts.

    Rows are NaN, +inf and -inf mixed with distinct finite scores, in a plane
    20000 wide. The flat buffer's gaps hold 1e4, above every finite score, so a
    read past a row's end selects it. A row with fewer than k finites returns
    them in column order, then -1. A row with more than k returns torch.topk's
    set with nonfinites at -inf.
    """
    plane = _ONE_WORKGROUP_MAX_ROW_WIDTH
    generator = torch.Generator(device="cuda")
    generator.manual_seed(0)
    for top_k in (512, 2048):
        # (row end, finite count): short, one under k, one over k, long.
        specs = [
            (5, 2),
            (300, 7),
            (top_k + 700, top_k - 1),
            (3 * top_k, top_k + 1),
            (9001, 2 * top_k + 5),
            (plane, 6 * top_k),
        ]
        rows = len(specs)
        row_ends = torch.tensor([n for n, _ in specs], dtype=torch.int32, device="cuda")
        lives = [_live_with_finite_count(n, f, generator) for n, f in specs]
        logits = torch.full((rows, plane), 1.0e9, device="cuda")
        for r, live in enumerate(lives):
            logits[r, : live.numel()] = live
        flat, starts = pack_rows(logits, row_ends)
        view = flat.as_strided((rows, flat.numel()), (0, 1))
        indices = torch.full((rows, top_k), -2, dtype=torch.int32, device="cuda")
        _decode(
            view,
            indices,
            top_k,
            seq_lens=row_ends,
            row_starts=starts,
            plane_width=plane,
            finite_only=True,
        )
        torch.cuda.synchronize()
        counts = [
            _check_finite_only_row(f"packed k={top_k} row {r}", indices[r], live, top_k)
            for r, live in enumerate(lives)
        ]
        _assert_straddles("packed", counts, top_k)
    print("[finite-only-packed] PASS")


@_needs_flydsl_decode("finite-only-next-n")
def test_flydsl_decode_finite_only_next_n():
    """finite_only with next_n > 1: each sequence owns next_n rows.

    Slot s of a sequence of length L ends at L - next_n + s + 1, so the slots
    share one score row and differ in how much of it is live. The columns past a
    row's end hold 1e9, which a read that ignores the row's end selects. Each
    row is compared with a torch reference on its live prefix alone.
    """
    width = _ONE_WORKGROUP_MAX_ROW_WIDTH
    generator = torch.Generator(device="cuda")
    generator.manual_seed(1)
    for top_k in (512, 2048):
        for next_n in (2, 4):
            # (sequence length, finite count of the full row)
            specs = [
                (next_n + 2, 3),
                (top_k + 300, top_k - 2),
                (top_k + 300, top_k + 2),
                (3 * top_k + 7, top_k + 50),
                (13001, 5),
                (width, 7 * top_k // 2),
            ]
            batch = len(specs)
            rows = batch * next_n
            seq_lens = torch.tensor(
                [n for n, _ in specs], dtype=torch.int32, device="cuda"
            )
            slot = torch.arange(rows, dtype=torch.int32, device="cuda") % next_n
            row_ends = seq_lens.repeat_interleave(next_n) - next_n + slot + 1
            logits = torch.full((rows, width), 1.0e9, device="cuda")
            for seq, (n, f) in enumerate(specs):
                base = _live_with_finite_count(n, f, generator)
                for s in range(next_n):
                    end = n - next_n + s + 1
                    logits[seq * next_n + s, :end] = base[:end]
            indices = torch.full((rows, top_k), -2, dtype=torch.int32, device="cuda")
            _decode(
                logits,
                indices,
                top_k,
                next_n=next_n,
                seq_lens=seq_lens,
                finite_only=True,
            )
            torch.cuda.synchronize()
            ends = row_ends.tolist()
            counts = [
                _check_finite_only_row(
                    f"next_n={next_n} k={top_k} row {r} (end {ends[r]})",
                    indices[r],
                    logits[r, : ends[r]],
                    top_k,
                )
                for r in range(rows)
            ]
            _assert_straddles(f"next_n={next_n}", counts, top_k)
    print("[finite-only-next-n] PASS")


@_needs_flydsl_decode("compact")
def test_flydsl_decode_compact_long_row():
    """The compact build keeps a short candidate list and falls back past it.

    The tied row and the ranked row stay within ``_COMPACT_LIMIT`` candidates
    and take the compact passes; the overflow row has one more, so the same
    build finishes on the full row. k is 512, the indexer block budget. Higher
    scores sit at lower columns, the order the stable scatter writes.

    The live row runs through the band the gate opens: exactly
    ``_COMPACT_MIN_ROW`` (which keeps the full passes), one past it with a tail
    short of a vector, a vector-aligned row, and the L=81920 and 98304 QSA rows.
    The buffer is vector-aligned and holds a huge finite score past the live
    row, so a read that ignores the row length selects it.
    """
    torch.set_default_device("cuda:0")
    k = 512
    tie_n = 600
    overflow_n = _COMPACT_LIMIT + 1
    arch = get_gfx_runtime()
    launcher = build_topk_per_row_decode_one_workgroup_module(
        k,
        wave_size=get_warp_size(arch),
        write_values=False,
        compact=True,
    )
    for row_len in (
        _COMPACT_MIN_ROW,
        _COMPACT_MIN_ROW + 1,
        _COMPACT_MIN_ROW + 4,
        20480,
        24576,
        32768,
    ):
        width = (row_len + 3) // 4 * 4
        if not k < tie_n <= _COMPACT_LIMIT < overflow_n < row_len:
            raise AssertionError(
                f"compact bounds do not separate the rows: row_len={row_len} "
                f"k={k} tie={tie_n} limit={_COMPACT_LIMIT} overflow={overflow_n}"
            )
        rows = 3
        logits = torch.zeros(rows, width, dtype=torch.float32, device="cuda")
        logits[:, row_len:] = 1.0e9
        logits[0, :tie_n] = 1.0
        base = row_len - k
        logits[1, base:row_len] = torch.arange(
            k, 0, -1, device="cuda", dtype=torch.float32
        )
        logits[2, :overflow_n] = 1.0
        row_ends = torch.full((rows,), row_len, dtype=torch.int32, device="cuda")
        indices = torch.full((rows, k), -2, dtype=torch.int32, device="cuda")
        _launch_fn(launcher, row_ends, width)(logits, indices, None)
        torch.cuda.synchronize()
        expected = torch.tensor(
            [list(range(k)), list(range(base, row_len)), list(range(k))],
            dtype=torch.int32,
            device="cuda",
        )
        if not torch.equal(indices, expected):
            raise AssertionError(
                f"compact indices at row_len {row_len}:\n{indices.tolist()}"
            )
    print("[compact] PASS")


# (case, width, row_len, top_k), through the public wrapper, which serves up to
# _ONE_WORKGROUP_MAX_ROW_WIDTH columns. all_finite: the isfinite remap on a full
# row. sparse_pack: k-1 finite scores on a row longer than k (histogram, then
# finish_finite). short_pack: the live row is shorter than k, so the early
# finish_finite runs. The buffer stays at least k wide: the wrapper rejects
# k past the allocated width.
_FINITE_ONLY_SHAPES = (
    ("all_finite", 4096, 4096, 512),
    ("all_finite", 4096, 4096, 2048),
    ("all_finite", 16384, 16384, 512),
    ("all_finite", 16384, 16384, 2048),
    ("all_finite", 20000, 20000, 512),
    ("all_finite", 20000, 20000, 2048),
    ("sparse_pack", 16384, 16384, 512),
    ("short_pack", 4096, 64, 512),
)
# Row counts: one row, the 16-row MTP block and the 64-row decode limit, plus 8
# and 32.
_ROW_COUNTS = (1, 8, 16, 32, 64)

# The same cases past the wrapper's width, which rejects finite_only. They build
# the one-workgroup module with compact=True and finite_only=True and time it
# against the same build with compact=False. mixed_*: NaN, +inf and -inf
# scattered through a row longer than _COMPACT_MIN_ROW, with _n_high(kind, k)
# finite candidates in one first-pass bucket. A row_len below width is a padded
# table, whose buffer past row_len holds a huge finite score.
_FINITE_ONLY_WIDE_SHAPES = (
    ("all_finite", 32768, 32768, 512),
    ("sparse_pack", 32768, 32768, 512),
    ("mixed_tight", 32768, 32768, 512),
    ("mixed_at_limit", 32768, 32768, 512),
    ("mixed_overflow", 32768, 32768, 512),
    ("mixed_tight", 65536, 32768, 512),
    ("mixed_at_limit", 65536, 32768, 512),
    ("mixed_tight", 32768, 32768, 2048),
    ("mixed_at_limit", 32768, 32768, 2048),
    # The band past the gate: a row one past it in an aligned buffer, the
    # QSA shapes at L=81920 and 98304, and a padded table around a 24576 row.
    ("mixed_tight", 20004, 20001, 512),
    ("mixed_at_limit", 20004, 20001, 512),
    ("mixed_tight", 20480, 20480, 512),
    ("mixed_tight", 24576, 24576, 512),
    ("mixed_at_limit", 24576, 24576, 512),
    ("mixed_overflow", 24576, 24576, 512),
    ("mixed_tight", 32768, 24576, 512),
    ("mixed_at_limit", 32768, 24576, 512),
    # QSA at L=256k and 512k: rows past 32768 take finite_only with compact.
    ("mixed_tight", 65536, 65536, 512),
    ("mixed_at_limit", 65536, 65536, 512),
    ("mixed_tight", 131072, 131072, 512),
    ("mixed_at_limit", 131072, 131072, 512),
)


def _n_high(kind, top_k):
    """Candidates per row: k (tight), _COMPACT_LIMIT (at_limit), or one past it
    (overflow), where both builds finish on the full row."""
    return {
        "tight": top_k,
        "at_limit": _COMPACT_LIMIT,
        "overflow": _COMPACT_LIMIT + 1,
    }[kind]


# Every non-candidate score is random filler in [0, _COMPACT_FILLER), below all
# candidates and spread over many first-pass buckets, as QSA's continuous scores
# are: the full build takes 33-34 us at 32768 columns on them and on this
# filler, 58 us on a constant one.
_COMPACT_FILLER = 100.0

# (distribution, width, top_k), past _COMPACT_MIN_ROW, which the public wrapper
# never hands to this kernel. The band just past the gate (_COMPACT_BAND_WIDTHS)
# is paged QSA at L=81920 (20480 columns) and up; k is 512 there, the indexer
# block budget. 20004 is the first vector-aligned width past the gate; every
# width is a multiple of 4, as QSA's page-aligned score rows are.
_COMPACT_BAND_WIDTHS = (_COMPACT_MIN_ROW + 4, 20480, 24576, 28672)
_COMPACT_SHAPES = (
    tuple(
        (distribution, width, top_k)
        for width in (32768, 65536, 131072)
        for top_k in (512, 2048)
        for distribution in ("tight", "at_limit")
    )
    + tuple(("overflow", 32768, top_k) for top_k in (512, 2048))
    + tuple(
        (distribution, width, 512)
        for width in _COMPACT_BAND_WIDTHS
        for distribution in ("tight", "at_limit")
    )
    + (("overflow", 24576, 512),)
)
# (placement, highs). contiguous_tied: one run of equal scores, the control.
# scattered_tied: equal scores at random columns, so the column-order tie-break
# picks the lowest candidate columns out of order in memory. scattered_distinct:
# distinct scores at random columns, which exercises the second and third radix
# passes and is closest to real indexer scores.
_COMPACT_LAYOUTS = (
    ("contiguous", "tied"),
    ("scattered", "tied"),
    ("scattered", "distinct"),
)


def _one_workgroup_run(top_k, write_values, row_ends, width, **build_kwargs):
    """A one-workgroup build (`build_kwargs` are compact and finite_only) over
    full rows ending at `row_ends`, as run(logits, indices, values)."""
    launcher = build_topk_per_row_decode_one_workgroup_module(
        top_k,
        wave_size=get_warp_size(get_gfx_runtime()),
        write_values=write_values,
        **build_kwargs,
    )
    return _launch_fn(launcher, row_ends, width)


def _run_and_record(ret, name, run, logits, top_k, write_values, row_len, check):
    """Time `run` and add its us, TFLOPS, TB/s and error to `ret` as `name`.

    The outputs start as sentinels (-2 and NaN) that a correct run never leaves
    behind. check(name, indices, values) returns the build's error. The roofline
    is the same for every candidate so the columns compare: one key
    classification per live score, one read of that span, the index write, and
    the value write when the build stores values.
    """
    rows = logits.shape[0]
    indices = torch.full((rows, top_k), -2, dtype=torch.int32, device="cuda")
    values = None
    if write_values:
        values = torch.full((rows, top_k), float("nan"), device="cuda")
    (got_idx, got_vals), us = run_perftest(run, logits, indices, values)
    err = check(name, got_idx, got_vals)
    nbytes = rows * row_len * logits.element_size() + got_idx.nbytes
    if got_vals is not None:
        nbytes += got_vals.nbytes
    ret[f"{name} us"] = us
    ret[f"{name} TFLOPS"] = rows * row_len / us / 1e6
    ret[f"{name} TB/s"] = nbytes / us / 1e6
    ret[f"{name} err"] = err


def _pad_to_width(live, width):
    """`live` as the first columns of a [rows, width] buffer. The columns past it
    hold a huge finite score, so a read that ignores the row length selects it."""
    if live.shape[1] == width:
        return live
    logits = torch.full((live.shape[0], width), 1.0e9, device="cuda")
    logits[:, : live.shape[1]] = live
    return logits


def _check_exact(name, ref, got):
    err = checkAllclose(
        ref.to(dtypes.fp32),
        got.to(dtypes.fp32),
        rtol=0,
        atol=0,
        tol_err_ratio=0,
        msg=f"{name}: ",
    )
    assert err == 0, f"{name}: {err:.2%} of elements outside rtol/atol"
    return err


def _emit_summary(title, rows):
    frame = pd.DataFrame(rows)
    text = frame.to_markdown(index=False)
    aiter.logger.info("%s summary (markdown):\n%s", title, text)
    print(f"[{title}] PASS")


def _pack_logits(num_rows, width, row_len, n_finite):
    """NaN, +inf and -inf in the live prefix, plus n_finite finite scores.

    The finite columns are not a prefix and shift by row. Column 0 is +inf,
    column 1 is -inf, and the middle of the live row is +inf. Past row_len
    the buffer holds a huge finite score, so a read that ignores the length
    selects it.
    """
    live = torch.full((num_rows, row_len), float("nan"), device="cuda")
    live[:, 0] = float("inf")
    live[:, 1] = float("-inf")
    live[:, row_len // 2] = float("inf")
    blocked = torch.zeros(row_len, dtype=torch.bool, device="cuda")
    blocked[0] = True
    blocked[1] = True
    blocked[row_len // 2] = True
    pool = (~blocked).nonzero(as_tuple=False).flatten()
    if n_finite > int(pool.numel()):
        raise AssertionError(f"{n_finite} finites do not fit in row {row_len}")
    for row in range(num_rows):
        shift = row % int(pool.numel())
        cols = torch.sort(torch.cat((pool[shift:], pool[:shift]))[:n_finite]).values
        live[row, cols] = torch.arange(
            1, n_finite + 1, device="cuda", dtype=torch.float32
        )
    return _pad_to_width(live, width)


def _ranked_logits(num_rows, width):
    """Distinct finite scores, a different permutation on every row."""
    logits = torch.empty(num_rows, width, device="cuda", dtype=torch.float32)
    for row in range(num_rows):
        logits[row] = torch.randperm(width, device="cuda") + row * width
    return logits


def _finite_only_logits(num_rows, width, row_len, top_k, case):
    """Scores for a finite_only case, with its shape preconditions checked."""
    if row_len > width or top_k > width:
        raise AssertionError(f"row_len {row_len} k {top_k} width {width}")
    if case in ("sparse_pack", "all_finite") and (row_len != width or top_k >= width):
        raise AssertionError(f"{case} row {row_len} k {top_k} width {width}")
    if case == "short_pack":
        if row_len > top_k:
            raise AssertionError(f"short_pack row {row_len} exceeds k {top_k}")
        return _pack_logits(num_rows, width, row_len, 3)
    if case == "sparse_pack":
        return _pack_logits(num_rows, width, row_len, top_k - 1)
    if case == "all_finite":
        return _ranked_logits(num_rows, width)
    if case.startswith("mixed_"):
        if width <= _ONE_WORKGROUP_MAX_ROW_WIDTH or row_len <= _COMPACT_MIN_ROW:
            raise AssertionError(f"{case} needs a wide row past {_COMPACT_MIN_ROW}")
        n_high = _n_high(case.removeprefix("mixed_"), top_k)
        return _compact_problem(
            num_rows,
            width,
            top_k,
            n_high,
            "scattered",
            "distinct",
            row_len=row_len,
            nonfinite=True,
        )[0]
    raise AssertionError(f"unknown finite_only case {case}")


@benchmark()
def test_flydsl_decode_finite_only(case, width, row_len, top_k, num_rows, write_values):
    """finite_only on a row-bounded score table of `width` columns.

    Up to _ONE_WORKGROUP_MAX_ROW_WIDTH columns that is the public
    flydsl_top_k_per_row_decode with next_n 1 and seq_lens row_len. Past it the
    wrapper rejects finite_only, so the one-workgroup module is built directly
    and compact=True is timed against compact=False. Rows with at least k
    finite scores compare as sets, since the scatter writes radix-group column
    order; the pack cases compare indices in column order, then -1. Written
    values are also the score at the written index, and a -1 slot is -inf, so a
    value placed at another selected column fails.
    """
    torch.set_default_device("cuda:0")
    wide = width > _ONE_WORKGROUP_MAX_ROW_WIDTH
    logits = _finite_only_logits(num_rows, width, row_len, top_k, case)
    live = logits[:, :row_len]
    finite_per_row = torch.isfinite(live).sum(dim=1)
    if not bool((finite_per_row == finite_per_row[0]).all()):
        raise AssertionError("finite counts differ across rows")
    selects_set = int(finite_per_row[0]) >= top_k
    if selects_set == case.endswith("_pack"):
        raise AssertionError(f"{case}: {finite_per_row[0]} finites for k {top_k}")
    if case != "all_finite":
        for kind in (torch.isposinf, torch.isneginf, torch.isnan):
            if not bool(kind(live).any()):
                raise AssertionError(f"row is missing a nonfinite: {kind.__name__}")

    refs = [_finite_reference(row, top_k) for row in live]
    ref_idx = torch.stack([ref[0] for ref in refs])
    ref_vals = torch.stack([ref[1] for ref in refs])
    seq_lens = torch.full((num_rows,), row_len, dtype=torch.int32, device="cuda")
    # The default build ranks NaN above +inf, so it is not a finite_only result.
    # Past the wrapper's width the modes are the two builds of the module.
    if wide:
        modes = (("compact", True), ("full", False))
    elif case == "all_finite":
        modes = (("default", False), ("finite_only", True))
    else:
        modes = (("finite_only", True),)

    canon = (lambda x: torch.sort(x, dim=1).values) if selects_set else (lambda x: x)

    def check(name, got_idx, got_vals):
        err = _check_exact(f"{name} indices", canon(ref_idx), canon(got_idx))
        if write_values:
            _check_exact(f"{name} values", canon(ref_vals), canon(got_vals))
            # The comparisons above match sets, so a value written at another
            # selected column would pass them. A -1 slot must hold -inf.
            at_index = torch.gather(logits, 1, got_idx.clamp(min=0).long())
            at_index = at_index.masked_fill(got_idx < 0, float("-inf"))
            _check_exact(f"{name} value at index", at_index, got_vals)
        return err

    ret = {"gfx": get_gfx_runtime()}
    for name, flag in modes:
        if wide:
            run = _one_workgroup_run(
                top_k, write_values, seq_lens, width, compact=flag, finite_only=True
            )
        else:

            def run(logits, indices, values, finite_only=flag):
                _decode(
                    logits,
                    indices,
                    top_k,
                    seq_lens=seq_lens,
                    values=values,
                    arch=get_gfx_runtime(),
                    finite_only=finite_only,
                )
                return indices, values

        _run_and_record(ret, name, run, logits, top_k, write_values, row_len, check)
    return ret


def _compact_problem(
    num_rows,
    width,
    top_k,
    n_high,
    placement,
    highs,
    row_len=None,
    nonfinite=False,
):
    """n_high candidates per row over random filler, and the expected top-k.

    placement: contiguous is one run from a per-row column, scattered is random
    columns. highs: tied is 4096 + row, distinct is 2048 + j/16 for a random
    permutation j. Both stay inside one first-pass bucket, above the filler
    (below 2048), so the first threshold's candidate count is n_high.

    The live row is the first row_len columns (default width); past it the
    buffer holds a huge finite score, so a read that ignores the length selects
    it. nonfinite puts NaN, +inf and -inf at columns that repeat on every row
    and cover about a third of the live row. The candidates land on the other
    columns, as finite_only sends nonfinites to -inf's bucket.

    The expected indices are stable_reference's: the k largest in column order,
    the lowest columns first among ties, and the values at them.
    """
    row_len = width if row_len is None else row_len
    cols = torch.arange(row_len, device="cuda")
    pattern = torch.zeros(row_len, device="cuda")
    if nonfinite:
        pattern[cols % 13 == 8] = float("-inf")
        pattern[cols % 11 == 5] = float("inf")
        pattern[cols % 7 == 3] = float("nan")
    pool = torch.isfinite(pattern).nonzero(as_tuple=False).flatten()
    if not top_k <= n_high <= int(pool.numel()):
        raise AssertionError(f"k {top_k}, {n_high} highs, {pool.numel()} columns")
    generator = torch.Generator(device="cuda")
    generator.manual_seed(0)
    filler = (
        torch.rand(num_rows, row_len, generator=generator, device="cuda")
        * _COMPACT_FILLER
    )
    live = torch.where(torch.isfinite(pattern), filler, pattern)
    for row in range(num_rows):
        if placement == "contiguous":
            shift = row % 7
            if nonfinite or shift + n_high > row_len:
                raise AssertionError(f"spike of {n_high} at {shift} in {row_len}")
            high_cols = torch.arange(shift, shift + n_high, device="cuda")
        elif placement == "scattered":
            perm = torch.randperm(int(pool.numel()), generator=generator, device="cuda")
            high_cols = torch.sort(pool[perm[:n_high]]).values
        else:
            raise AssertionError(f"unknown compact placement {placement}")
        if highs == "tied":
            live[row, high_cols] = 4096.0 + row
        elif highs == "distinct":
            rank = torch.randperm(n_high, generator=generator, device="cuda")
            live[row, high_cols] = 2048.0 + rank.to(torch.float32) / 16.0
        else:
            raise AssertionError(f"unknown compact highs {highs}")
    # The candidates are the only finite scores of 2048 or more.
    found = (torch.isfinite(live) & (live >= 2048.0)).sum(dim=1)
    if not bool((found == n_high).all()):
        raise AssertionError(f"expected {n_high} candidates per row, got {found}")
    masked = torch.where(torch.isfinite(live), live, torch.full_like(live, -torch.inf))
    ref_idx = stable_reference(masked, top_k).to(torch.int32)
    ref_vals = torch.gather(live, 1, ref_idx.long())
    return _pad_to_width(live, width), ref_idx, ref_vals


@benchmark()
def test_flydsl_decode_compact(
    distribution, width, top_k, num_rows, placement, highs, write_values
):
    """compact=True against the same one-workgroup build with compact=False.

    The wrapper never sets compact and does not launch this kernel past 20000
    columns, so both candidates call the builder. The filler below the
    _n_high(distribution, top_k) candidates is random, as real scores are. Tied
    candidates compare in column order, distinct ones by column, since the
    scatter writes them in radix-group order. Each written value must also
    equal the score at its written index.
    """
    torch.set_default_device("cuda:0")
    if width <= _COMPACT_MIN_ROW:
        raise AssertionError(f"compact needs a row longer than {_COMPACT_MIN_ROW}")
    n_high = _n_high(distribution, top_k)
    logits, ref_idx, ref_vals = _compact_problem(
        num_rows, width, top_k, n_high, placement, highs
    )
    row_ends = torch.full((num_rows,), width, dtype=torch.int32, device="cuda")

    def check(name, got_idx, got_vals):
        if highs == "tied":
            cmp_idx, cmp_vals = got_idx, got_vals
        else:
            order = torch.argsort(got_idx, dim=1)
            cmp_idx = torch.gather(got_idx, 1, order)
            cmp_vals = None if got_vals is None else torch.gather(got_vals, 1, order)
        err = _check_exact(f"{name} indices", ref_idx, cmp_idx)
        if write_values:
            _check_exact(f"{name} values", ref_vals, cmp_vals)
            # An unwritten slot still holds -2 or NaN, which this rejects.
            _check_exact(
                f"{name} value at index",
                torch.gather(logits, 1, got_idx.long().clamp(min=0)),
                got_vals,
            )
        return err

    ret = {"gfx": get_gfx_runtime(), "n_high": n_high}
    for name, compact in (("full", False), ("compact", True)):
        run = _one_workgroup_run(top_k, write_values, row_ends, width, compact=compact)
        _run_and_record(ret, name, run, logits, top_k, write_values, width, check)
    return ret


# (width, row_len) of the QSA indexer's score table in the compact band: L=81920
# to 524288 at compress ratio 4, and a padded table of 65536 columns around a
# 24576 or 32768 row. k is 512, the indexer block budget.
_QSA_LIKE_SHAPES = (
    (20480, 20480),
    (24576, 24576),
    (32768, 32768),
    (65536, 65536),
    (131072, 131072),
    (65536, 32768),
    (65536, 24576),
)
_QSA_LIKE_HEADS = 4
_QSA_LIKE_HEAD_DIM = 128


def _qsa_like_logits(num_rows, width, row_len):
    """Indexer scores as QSA computes them: ReLU-sum over heads of q . k_bar.

    q and k_bar are seeded normals rounded through bf16, scaled by
    head_dim ** -0.5. The scores are continuous with about 6% exact zeros
    (every head's dot negative), and no nonfinite column in the live row. Past
    row_len the buffer holds a huge finite score, so a read that ignores the
    length selects it.
    """
    generator = torch.Generator(device="cuda")
    generator.manual_seed(0)
    q = torch.randn(
        num_rows,
        _QSA_LIKE_HEADS,
        _QSA_LIKE_HEAD_DIM,
        generator=generator,
        device="cuda",
    ).to(dtypes.bf16)
    k_bar = torch.randn(
        row_len, _QSA_LIKE_HEAD_DIM, generator=generator, device="cuda"
    ).to(dtypes.bf16)
    dots = torch.einsum("mhd,nd->mhn", q.float(), k_bar.float())
    live = torch.relu(dots).sum(dim=1) * _QSA_LIKE_HEAD_DIM**-0.5
    return _pad_to_width(live.contiguous(), width)


def _first_pass_candidates(live, top_k):
    """Per row: scores in or above the first-pass bucket of the k-th largest,
    and how many of those are strictly above it.

    This is the kernel's first radix pass: the 11 high bits of the ordered key.
    The compact path holds the first count, which must fit _COMPACT_LIMIT, and
    the second is the part that is already selected before the later passes.
    """
    bits = live.view(torch.int32)
    key = torch.where(bits < 0, ~bits, bits | torch.iinfo(torch.int32).min)
    bucket = (key >> 21) & 0x7FF
    kth = torch.topk(live, top_k, dim=1).values[:, -1:]
    kth_bits = kth.view(torch.int32)
    kth_key = torch.where(
        kth_bits < 0, ~kth_bits, kth_bits | torch.iinfo(torch.int32).min
    )
    kth_bucket = (kth_key >> 21) & 0x7FF
    return (bucket >= kth_bucket).sum(dim=1), (bucket > kth_bucket).sum(dim=1)


@benchmark()
def test_flydsl_decode_compact_qsa_like(width, row_len, num_rows, write_values):
    """compact=True against compact=False, both finite_only, on QSA-like scores.

    The scores are what the QSA indexer produces, not planted candidates: the
    first-threshold candidates are mostly a few hundred to a couple of thousand,
    and some lie above the threshold bucket, a path the planted cases leave out.
    Each build is compared with torch.topk by the values at its selected columns
    (a boundary tie may pick either column), and the two builds must select the
    same columns.
    """
    torch.set_default_device("cuda:0")
    top_k = 512
    if row_len <= _COMPACT_MIN_ROW or row_len > width:
        raise AssertionError(f"row_len {row_len} width {width}")
    logits = _qsa_like_logits(num_rows, width, row_len)
    live = logits[:, :row_len]
    candidates, above = _first_pass_candidates(live, top_k)
    if int(candidates.max()) > _COMPACT_LIMIT:
        raise AssertionError(
            f"QSA-like candidates {candidates.tolist()} overflow {_COMPACT_LIMIT}"
        )
    # The planted cases have nothing above the threshold bucket. Some real row
    # must, or this case repeats them.
    if int(above.max()) == 0:
        raise AssertionError("no QSA-like row has candidates above the threshold")
    ref_vals = torch.topk(live, top_k, dim=1).values
    row_lens = torch.full((num_rows,), row_len, dtype=torch.int32, device="cuda")
    selected = {}

    def check(name, got_idx, got_vals):
        if bool((got_idx < 0).any()) or bool((got_idx >= row_len).any()):
            raise AssertionError(f"{name}: index outside the live row")
        picked = torch.gather(logits, 1, got_idx.long())
        err = _check_exact(
            f"{name} values at indices",
            torch.sort(ref_vals, dim=1, descending=True).values,
            torch.sort(picked, dim=1, descending=True).values,
        )
        if write_values:
            _check_exact(f"{name} written values", picked, got_vals)
        selected[name] = torch.sort(got_idx, dim=1).values
        return err

    ret = {
        "gfx": get_gfx_runtime(),
        "candidates min": int(candidates.min()),
        "candidates max": int(candidates.max()),
        "above max": int(above.max()),
    }
    for name, compact in (("full", False), ("compact", True)):
        run = _one_workgroup_run(
            top_k, write_values, row_lens, width, compact=compact, finite_only=True
        )
        _run_and_record(ret, name, run, logits, top_k, write_values, row_len, check)
    builds_differ = bool((selected["full"] != selected["compact"]).any())
    ret["builds err"] = float(builds_differ)
    assert not builds_differ, (
        f"QSA-like rows={num_rows} width={width} row_len={row_len} "
        f"write_values={write_values}: full and compact builds selected "
        "different indices"
    )
    return ret


def _flat(point):
    return sum(map(_flat, point), ()) if isinstance(point, tuple) else (point,)


def _sweep(title, test, *axes):
    """`test` over every combination of `axes`, summarized as a table. A
    combination's entries, tuples flattened, are the test's arguments in order."""
    _emit_summary(title, [test(*_flat(point)) for point in itertools.product(*axes)])


@_needs_flydsl_decode("compact-qsa-like-bench")
def test_flydsl_decode_compact_qsa_like_bench():
    _sweep(
        "flydsl decode compact qsa-like",
        test_flydsl_decode_compact_qsa_like,
        _QSA_LIKE_SHAPES,
        _ROW_COUNTS,
        (False, True),
    )


@_needs_flydsl_decode("finite-only-bench")
def test_flydsl_decode_finite_only_bench():
    _sweep(
        "flydsl decode finite_only",
        test_flydsl_decode_finite_only,
        _FINITE_ONLY_SHAPES + _FINITE_ONLY_WIDE_SHAPES,
        _ROW_COUNTS,
        (False, True),
    )


@_needs_flydsl_decode("compact-bench")
def test_flydsl_decode_compact_bench():
    _sweep(
        "flydsl decode compact",
        test_flydsl_decode_compact,
        _COMPACT_SHAPES,
        _ROW_COUNTS,
        _COMPACT_LAYOUTS,
        (False, True),
    )


# Sweep points kept in the default run: the paths the other regressions leave
# out. Values written under finite_only (the -1 and -inf padding, the selected
# scores), and compact built with finite_only, with values, past the gate, on
# planted and QSA-like scores. Each runs the sweep's own exact checks.
# (case, width, row_len, top_k, num_rows, write_values)
_FINITE_ONLY_POINTS = (
    ("all_finite", 4096, 4096, 512, 8, True),
    ("sparse_pack", 16384, 16384, 512, 8, True),
    ("short_pack", 4096, 64, 512, 8, True),
    ("mixed_tight", 24576, 24576, 512, 8, True),
    ("mixed_at_limit", 32768, 24576, 512, 8, True),
    ("mixed_overflow", 24576, 24576, 512, 8, True),
)
# (distribution, width, top_k, num_rows, placement, highs, write_values)
_COMPACT_POINTS = (
    ("tight", 32768, 512, 8, "contiguous", "tied", True),
    ("at_limit", 32768, 512, 8, "scattered", "distinct", True),
    ("overflow", 24576, 512, 8, "scattered", "tied", True),
)
# (width, row_len, num_rows, write_values)
_QSA_LIKE_POINTS = ((20480, 20480, 8, True), (65536, 32768, 8, True))


@_needs_flydsl_decode("sweep-points")
def test_flydsl_decode_sweep_points():
    """The fixed sweep points above, through the sweep tests themselves."""
    for test, points in (
        (test_flydsl_decode_finite_only, _FINITE_ONLY_POINTS),
        (test_flydsl_decode_compact, _COMPACT_POINTS),
        (test_flydsl_decode_compact_qsa_like, _QSA_LIKE_POINTS),
    ):
        for point in points:
            test(*point)
    print("[sweep-points] PASS")


_REGRESSIONS = {
    "finite-only": test_flydsl_decode_finite_only_drops_nonfinite,
    "finite-only-errors": test_flydsl_decode_finite_only_errors,
    "finite-only-packed": test_flydsl_decode_finite_only_packed,
    "finite-only-next-n": test_flydsl_decode_finite_only_next_n,
    "compact": test_flydsl_decode_compact_long_row,
    "sweep-points": test_flydsl_decode_sweep_points,
}

# Benchmark sweeps: selectable with --regressions but not run by default.
_BENCHMARKS = {
    "finite-only-bench": test_flydsl_decode_finite_only_bench,
    "compact-bench": test_flydsl_decode_compact_bench,
    "compact-qsa-like-bench": test_flydsl_decode_compact_qsa_like_bench,
}


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter, description=__doc__
    )
    parser.add_argument(
        "--regressions",
        choices=list(_REGRESSIONS) + list(_BENCHMARKS),
        nargs="*",
        default=list(_REGRESSIONS),
        help=f"""Checks to run. The benchmark sweeps ({", ".join(_BENCHMARKS)})
        are not run by default; name them explicitly to run them.""",
    )
    args = parser.parse_args()
    checks = {**_REGRESSIONS, **_BENCHMARKS}
    for name in args.regressions:
        checks[name]()


if __name__ == "__main__":
    main()
