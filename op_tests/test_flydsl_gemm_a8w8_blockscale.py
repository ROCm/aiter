# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Correctness and resources of the FlyDSL 8-wave FP8 blockscale GEMM (gfx950).

The correctness cases call the kernel directly, without tuned-CSV dispatch.
They cover K=256, partial M and N tiles, N below one tile (N <= 128, with and
without the rotated K walk of K >= 1024), last N tiles of 64 and 128 columns
on the half-N body, plain B's N % 16 == 8, M <= 128 with each of 32, 64 and
128 live rows, narrow 256x128 tiles (all rows or 128 live rows) and short
32, 64 and 128-row tiles of 128 columns, the latter with and without the
four-slot LDS ring, mixed grids (full tiles, then the last M tiles as
256x128 tiles) and split-K (2 to 8 splits, even and uneven, over narrow,
live-row and full tiles, with and without the ring and the direct C store),
each in at least one B layout and output dtype. Each case pins its plan, so
every body runs at the tails whatever the planner picks there; the coverage
test checks that every kernel variant the tuned CSVs reach is one of them.
C sits inside a sentinel-filled buffer, so the test also catches unwritten
elements and stores outside C. Launchers are reused across M, as the
adapter's cache of one launcher per plan does in serving. A K=256 grid that
fills the GPU and two split-K grids are launched 400 times with idle gaps and
every launch must match the first, which catches intermittent races and a
nondeterministic fold. Split-K launches also run in CUDA graphs, interleaved
with each other and with eager launches, after stale tickets an interrupted
launch would leave, and with their first compile inside a capture. The
routing test checks that the tuned ops reach FlyDSL exactly where a row says
flydsl.

The planner, coverage, AOT probe and resource tests need no GPU and run on
any runner: the resource test compiles every plan for gfx950 with the GPUs
hidden and requires zero scratch at the 8-wave register budget.

Run:
    python op_tests/test_flydsl_gemm_a8w8_blockscale.py
"""

import glob
import os
import re
import subprocess
import sys
import textwrap
import time

import numpy as np
import pandas as pd
import pytest
import torch

import aiter
import aiter.ops.flydsl.gemm_a8w8_blockscale as adapter
import aiter.ops.gemm_op_a8w8 as gemm_op
from aiter.jit.core import AITER_CONFIGS
from aiter.jit.utils.build_targets import torch_processor_count_to_cu
from aiter.ops.flydsl.gemm_a8w8_blockscale import run_gemm_a8w8_blockscale
from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_blockscale_common import (
    VALIDATED_CU_NUM,
    kernel_fits_shape,
    kernelInstance,
)
from aiter.ops.flydsl.kernels.blockscale_8wave.plan import (
    FULL_TILE,
    TICKET_HALF,
    TICKET_STRIDE,
    Plan,
    SkinnyPlan,
    plan_fits,
    plan_gemm,
)
from aiter.ops.flydsl.kernels.blockscale_8wave.variant import tile_variant
from aiter.ops.shuffle import shuffle_weight
from aiter.utility.graph_alloc import ROUTES_INSIDE_CAPTURE


def _on_validated_gpu():
    if not torch.cuda.is_available():
        return False
    props = torch.cuda.get_device_properties(0)
    gfx = props.gcnArchName.split(":", 1)[0]
    cu_num = torch_processor_count_to_cu(gfx, props.multi_processor_count)
    return gfx == "gfx950" and cu_num == VALIDATED_CU_NUM


# The planner, coverage, AOT probe and resource tests run without it.
gpu = pytest.mark.skipif(
    not _on_validated_gpu(),
    reason="FlyDSL blockscale GEMM requires a 256-CU gfx950 (MI350X/MI355X)",
)

BF16, FP16 = torch.bfloat16, torch.float16

FULL = FULL_TILE
NARROW = Plan(tile_n=128)
MIXED = Plan(mixed=True)


def live(rows, tile_n=256):
    return Plan(tile_n=tile_n, live_rows=rows)


def short(rows):
    return Plan(tile_m=rows, tile_n=128, live_rows=rows)


def split(splits, rows=256, tile_n=128):
    return Plan(tile_n=tile_n, live_rows=rows, splits=splits)


def skinny(waves, depth=4, a_rows=0):
    return SkinnyPlan(waves=waves, depth=depth, a_rows=a_rows)


def m_blocks(depth):
    return SkinnyPlan(waves=1, depth=depth, m_blocks=True)


# (M, N, K, preshuffle_b, out dtype, plan).
CASES = [
    # 256x256 tiles
    (256, 512, 256, False, BF16, FULL),  # whole tiles, single-iteration K loop
    (256, 512, 256, True, FP16, FULL),
    (257, 576, 512, False, BF16, FULL),  # one-row M tail, 64-column N tail
    (257, 576, 512, True, BF16, FULL),
    # 128-column N tail: half-N body, both repeats
    (300, 384, 1024, False, FP16, FULL),
    (300, 384, 1024, True, BF16, FULL),
    # MiMo QKV N: 64-column tail on the half-N body
    (600, 3392, 1024, True, BF16, FULL),
    (1000, 1344, 2048, False, FP16, FULL),  # M and N tails together
    (1000, 1344, 2048, True, BF16, FULL),
    (300, 200, 512, False, BF16, FULL),  # N % 16 == 8, plain B only
    # N <= 128: the right half of every tile is padding
    (257, 64, 256, False, FP16, FULL),
    (257, 128, 256, True, BF16, FULL),
    (300, 128, 512, True, BF16, FULL),
    (300, 80, 1024, True, FP16, FULL),  # K >= 1024: K walk rotated per XCD
    (520, 120, 2048, False, BF16, FULL),
    # M <= 128: one M tile with 32, 64 or 128 live rows
    # One row; N below one tile and one scale block
    (1, 208, 1024, True, BF16, live(32)),
    (1, 208, 1024, False, FP16, live(32)),
    # 32 rows: dword A loads; single-iteration K loop
    (32, 576, 256, True, BF16, live(32)),
    (17, 384, 512, False, FP16, live(32)),
    (33, 1344, 1024, True, FP16, live(64)),  # 64 rows: one live M slice
    (64, 1344, 2048, False, BF16, live(64)),  # plain B: K walk rotated per N tile
    (100, 3392, 512, False, FP16, live(128)),  # 128 rows: no bottom half
    (128, 3392, 1024, True, BF16, live(128)),
    (65, 120, 2048, False, BF16, live(128)),  # 128 rows and N <= 128: LDS ring
    (128, 64, 256, True, FP16, live(128)),
    (64, 128, 1024, False, BF16, live(64)),  # one live slice, N <= 128: LDS ring
    # 256x128 tiles: every row, or one M tile with 128 live rows
    (257, 576, 512, False, BF16, NARROW),  # rows past M skipped, 64-column N tail
    (300, 384, 1024, True, FP16, NARROW),
    (1000, 1344, 2048, False, FP16, NARROW),
    (300, 200, 512, False, BF16, NARROW),
    (65, 1344, 256, True, BF16, live(128, 128)),  # single-iteration K loop
    (100, 3392, 512, False, FP16, live(128, 128)),  # ScaleA in fragment order
    (128, 3392, 1024, True, BF16, live(128, 128)),  # LDS ring, two live slices
    # Short tiles of 32, 64 or 128 rows by 128 columns: two-slot body at K=256,
    # the LDS ring at K >= 512 (one live slice) or K >= 1024 (two)
    (256, 512, 256, False, BF16, short(32)),
    (257, 576, 512, True, BF16, short(32)),  # one-trip ring, one-row M tail
    (1000, 1344, 2048, False, FP16, short(32)),
    (600, 3392, 256, True, BF16, short(64)),
    (300, 384, 1024, True, FP16, short(64)),
    (520, 200, 512, False, BF16, short(64)),  # N % 16 == 8
    (300, 576, 256, True, BF16, short(128)),
    (1000, 1344, 512, False, FP16, short(128)),  # two slots, ScaleA in fragment order
    (600, 3392, 1024, True, BF16, short(128)),  # LDS ring, two live slices
    (2048, 2048, 2048, False, BF16, short(128)),
    (1024, 3392, 4096, True, BF16, short(128)),  # K walk rotated per XCD
    # Mixed grids: 256x256 tiles on the first M tiles, then 256x128 tiles
    # (the M tiles that fill whole rounds of the CUs)
    (21848, 576, 512, False, BF16, MIXED),  # M tail and 64-column N tail
    (32900, 384, 1024, True, FP16, MIXED),  # 128-column N tail
    (11240, 1344, 2048, True, BF16, MIXED),  # two M tiles of narrow tiles
    (65700, 200, 512, False, BF16, MIXED),  # N % 16 == 8
    (4616, 3392, 6144, False, BF16, MIXED),  # the planner's choice
    # Split-K over 256x128 tiles with 32 live rows: C stored from registers
    (1, 7168, 7168, False, BF16, split(4, 32)),  # ring, 14-tile splits (4n + 2)
    (1, 3392, 6144, True, BF16, split(8, 32)),  # 64-column N tail
    (24, 3392, 6144, False, FP16, split(8, 32)),
    (17, 576, 1024, False, BF16, split(4, 32)),  # two-slot body, one trip a split
    (16, 4096, 4096, True, FP16, split(8, 32)),  # ring, one trip a split
    # 64 and 128 live rows, staged C
    (48, 576, 7168, False, BF16, split(8, 64)),  # uneven: 3 or 4 pairs a split
    (64, 1344, 4096, True, FP16, split(4, 64)),
    (100, 1344, 4096, False, BF16, split(2, 128)),  # ring, two live slices
    (128, 3392, 6144, True, BF16, split(2, 128)),
    # 256x256 tiles (N <= 128: half-N body), and all four quadrants
    (32, 120, 8192, False, BF16, split(8, 32, 256)),  # N % 16 == 8
    (64, 128, 8192, True, BF16, split(8, 256, 256)),
    (200, 128, 4096, False, FP16, split(2, 256, 256)),
    (256, 576, 2048, False, BF16, split(2, 256, 256)),
    # Skinny kernel, M <= 16: A through a 1, 2 or 4-row LDS slice
    (1, 7168, 7168, False, BF16, skinny(8, 7, 1)),  # every K block in flight
    (1, 7168, 7168, True, FP16, skinny(8, 7, 1)),
    (2, 2048, 1024, False, FP16, skinny(8, 4, 2)),  # one K block a wave
    (3, 2048, 512, True, BF16, skinny(4, 4, 4)),  # rows past M in the slice
    (4, 3392, 6144, False, BF16, skinny(8, 4, 4)),  # 64-column ScaleB tail
    (1, 2048, 2048, True, BF16, skinny(2, 4, 1)),  # 1 KB slice rows
    # A from global (K blocks strided over the waves), rows past M read zeros
    (5, 4096, 4096, True, BF16, skinny(8)),
    (16, 4096, 4096, False, FP16, skinny(8)),
    (11, 6144, 16384, True, BF16, skinny(8)),  # 16 K blocks a wave
    (16, 7168, 256, False, BF16, skinny(2)),
    (8, 2048, 1024, True, FP16, skinny(1)),  # one wave: no LDS reduction
    # Skinny kernel over 16x16 C blocks
    (256, 256, 256, False, BF16, m_blocks(2)),
    (512, 512, 512, False, FP16, m_blocks(4)),
    (512, 512, 512, True, BF16, m_blocks(4)),
    (100, 384, 512, False, BF16, m_blocks(4)),  # 4-row M tail
    (17, 48, 256, True, FP16, m_blocks(2)),  # one-row M tail
    (300, 208, 512, False, BF16, m_blocks(4)),  # 80-column ScaleB tail
    # Variants of tuned rows, at fewer rows than the rows' M: the MiMo decode
    # rows, the 36864- and 9216-wide plain-B rows, the preshuffled-B rows whose
    # N is no multiple of 256, and MiMo's short and narrow live-row tiles
    (1, 3392, 6144, True, BF16, skinny(8, 4, 1)),
    (2, 3392, 6144, True, FP16, skinny(8, 4, 2)),
    (4, 3392, 6144, True, BF16, skinny(8, 4, 4)),
    (100, 36864, 7168, False, BF16, FULL),
    (96, 36864, 7168, False, FP16, live(128)),
    (300, 128, 7168, False, BF16, FULL),
    (300, 9216, 7168, False, FP16, NARROW),
    (200, 9216, 7168, False, BF16, short(128)),
    (300, 3072, 1536, True, BF16, FULL),
    (300, 2240, 7168, True, FP16, FULL),
    (300, 2176, 4096, True, BF16, FULL),
    (300, 2112, 7168, True, BF16, FULL),
    (300, 2112, 7168, True, FP16, NARROW),
    (300, 16, 4096, True, BF16, FULL),
    (100, 3392, 6144, True, BF16, short(32)),
    (200, 3392, 6144, True, FP16, short(64)),
    (6, 32768, 6144, True, BF16, live(32, 128)),
]

# About one output rounding step: half a BF16 ulp, one FP16 ulp.
RTOL = {BF16: 2**-8, FP16: 2**-10}


def make_inputs(m, n, k):
    g = torch.Generator(device="cuda").manual_seed(m * 7 + n * 3 + k)
    x = (torch.randn(m, k, device="cuda", generator=g) * 2).to(torch.float8_e4m3fn)
    w = (torch.randn(n, k, device="cuda", generator=g) * 2).to(torch.float8_e4m3fn)
    x_scale = torch.rand(m, k // 128, device="cuda", generator=g) * 0.02 + 0.001
    w_scale = torch.rand(-(-n // 128), k // 128, device="cuda", generator=g) * 0.02
    return x, w, x_scale, w_scale + 0.001


def reference(x, w, x_scale, w_scale):
    n = w.shape[0]
    a = x.float() * x_scale.repeat_interleave(128, 1)
    b = w.float() * w_scale.repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)
    return a @ b.T


def prepare(m, n, k, preshuffle_b):
    x, w, x_scale, w_scale = make_inputs(m, n, k)
    ref = reference(x, w, x_scale, w_scale)

    if preshuffle_b:
        wq = shuffle_weight(w, layout=(16, 16))
        # Preshuffled B takes x_scale as [K/128, M] memory under an (M, K/128) view.
        xs = x_scale.transpose(0, 1).contiguous().view(m, k // 128)
    else:
        wq, xs = w, x_scale
    return x, wq, xs, w_scale, ref


def assert_matches(out, ref):
    rtol = RTOL[out.dtype]
    atol = 1e-3 * ref.abs().max().item()
    torch.testing.assert_close(out.float(), ref, rtol=rtol, atol=atol)


def run_and_check(m, n, k, preshuffle_b, out_dtype, plan=None):
    """plan: the plan to run instead of the planner's."""
    x, wq, xs, w_scale, ref = prepare(m, n, k, preshuffle_b)

    guard = 256 * n
    buf = torch.full(
        (guard + m * n + guard,), float("nan"), dtype=out_dtype, device="cuda"
    )
    out = buf[guard : guard + m * n].view(m, n)
    name = kernelInstance(preshuffle_b).name
    run_gemm_a8w8_blockscale(x, wq, xs, w_scale, out, name, preshuffle_b, plan)
    torch.cuda.synchronize()

    assert buf[:guard].isnan().all(), "kernel stored before the start of C"
    assert buf[guard + m * n :].isnan().all(), "kernel stored past the end of C"
    assert_matches(out, ref)


@gpu
@pytest.mark.parametrize("m,n,k,preshuffle_b,out_dtype,plan", CASES)
def test_flydsl_gemm_a8w8_blockscale(m, n, k, preshuffle_b, out_dtype, plan):
    run_and_check(m, n, k, preshuffle_b, out_dtype, plan)


# (N, K, preshuffle_b, out dtype, M in call order) on the cached launchers. The M
# values go up and down across 1, 2, 4, 16/17, 32-128, 300, 512/513, 2000-2305 and
# 4000-4616 rows, and at N=7168 K=256 past 256 full tiles.
REUSE = [
    (520, 7168, False, FP16, (16, 2000, 100, 300, 48, 4000, 1)),
    (2048, 512, True, BF16, (1, 300, 3, 17, 2000, 16, 2, 100)),
    (512, 512, False, BF16, (1, 17, 513, 300, 16, 512)),
    (3392, 6144, True, BF16, (4616, 1, 2305, 4, 4616)),
    (7168, 256, False, BF16, (2305, 1, 2048, 32768, 16, 2305)),
]


@gpu
@pytest.mark.parametrize("n,k,preshuffle_b,out_dtype,ms", REUSE)
def test_flydsl_gemm_a8w8_blockscale_reuses_launcher_across_variants(
    n, k, preshuffle_b, out_dtype, ms
):
    for m in ms:
        run_and_check(m, n, k, preshuffle_b, out_dtype)


def assert_repeats(m, n, k, preshuffle_b):
    """400 launches, with idle gaps, must each match the first bit for bit."""
    x, wq, xs, w_scale, ref = prepare(m, n, k, preshuffle_b)
    name = kernelInstance(preshuffle_b).name
    first = torch.full((m, n), float("nan"), dtype=BF16, device="cuda")
    run_gemm_a8w8_blockscale(x, wq, xs, w_scale, first, name, preshuffle_b)
    assert_matches(first, ref)
    out, differ = torch.empty_like(first), 0
    for i in range(400):
        if i % 50 == 0:
            torch.cuda.synchronize()
            time.sleep(0.5)
        out.fill_(float("nan"))
        run_gemm_a8w8_blockscale(x, wq, xs, w_scale, out, name, preshuffle_b)
        differ += (out.view(torch.int16) != first.view(torch.int16)).any()
    assert int(differ) == 0, f"{int(differ)} of 400 launches differ from the first"


@gpu
@pytest.mark.parametrize("m", [4096, 4608])
@pytest.mark.parametrize("preshuffle_b", [False, True])
def test_flydsl_gemm_a8w8_blockscale_k256_repeated(preshuffle_b, m):
    # An intermittent race shows only over many launches of a grid that fills the
    # GPU (256 work-groups at M=4096; 288 tiles at M=4608, more than the CUs), and
    # most often in a launch that follows an idle GPU.
    assert_repeats(m, 4096, 256, preshuffle_b)


@gpu
@pytest.mark.parametrize(
    "m,n,k,preshuffle_b", [(17, 7168, 7168, False), (112, 4096, 4096, True)]
)
def test_flydsl_gemm_a8w8_blockscale_splitk_repeated(m, n, k, preshuffle_b):
    # The last arrival folds the partials in split order whichever split
    # arrives last.
    assert plan_gemm(m, n, k, preshuffle_b).splits > 1
    assert_repeats(m, n, k, preshuffle_b)


# Split-K shapes of the graph and ticket tests: 4 splits over 56 tiles, and
# 2 splits over 32 tiles (M = 128 there takes short tiles, which never split).
SPLIT_SHAPES = ((17, 7168, 7168, False), (112, 4096, 4096, True))


def _split_runs(stream):
    """One (run into out, expected C) per SPLIT_SHAPES entry, expected from
    an eager launch on stream."""
    runs = []
    for m, n, k, ps in SPLIT_SHAPES:
        assert plan_gemm(m, n, k, ps).splits > 1
        x, wq, xs, w_scale, _ = prepare(m, n, k, ps)
        name = kernelInstance(ps).name

        def run(out, x=x, wq=wq, xs=xs, w_scale=w_scale, name=name, ps=ps):
            run_gemm_a8w8_blockscale(x, wq, xs, w_scale, out, name, ps)

        expected = torch.empty(m, n, dtype=BF16, device="cuda")
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run(expected)
        runs.append((run, expected))
    stream.synchronize()
    return runs


@gpu
@pytest.mark.parametrize("eager_first", [True, False])
def test_flydsl_gemm_a8w8_blockscale_splitk_graphs(eager_first):
    # Two graphs on one stream, each with split-K launches (two of one shape
    # in the first), replayed interleaved with each other and with eager
    # launches. eager_first: the stream's tickets exist before the captures,
    # which share them; otherwise each capture builds and zeroes its own.
    if not eager_first and not ROUTES_INSIDE_CAPTURE:
        pytest.skip("tickets first built in a capture need torch >= 2.10")
    stream = torch.cuda.Stream()
    runs = _split_runs(torch.cuda.Stream() if not eager_first else stream)
    (run_a, want_a), (run_b, want_b) = runs
    outs = [torch.empty_like(want) for want in (want_a, want_a, want_b)]
    graphs = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
    with torch.cuda.graph(graphs[0], stream=stream):
        run_a(outs[0])
        run_a(outs[1])
    with torch.cuda.graph(graphs[1], stream=stream):
        run_b(outs[2])
    eager = [torch.empty_like(want) for want in (want_a, want_b)]

    def run_eager():
        run_a(eager[0])
        run_b(eager[1])

    # (action, its outputs, their expected values)
    steps = {
        "g0": (graphs[0].replay, outs[:2], (want_a, want_a)),
        "g1": (graphs[1].replay, outs[2:], (want_b,)),
        "eager": (run_eager, eager, (want_a, want_b)),
    }
    with torch.cuda.stream(stream):
        for name in ("g0", "g1", "g1", "g0", "eager", "g0", "eager", "g1"):
            action, got, wants = steps[name]
            for out in got:
                out.fill_(float("nan"))
            action()
            stream.synchronize()
            for out, want in zip(got, wants, strict=True):
                assert torch.equal(out.view(torch.int16), want.view(torch.int16)), name


@gpu
def test_flydsl_gemm_a8w8_blockscale_splitk_stale_tickets():
    # A launch interrupted mid-way leaves counts in the ticket half it counted
    # on. The next launch counts on the other half and zeroes this one, so
    # neither it nor the one after miscounts.
    stream = torch.cuda.Stream()
    runs = _split_runs(stream)
    tickets = adapter._split_tickets(torch.device("cuda", 0), stream)
    for run, want in runs:
        stale = 1 - tickets.par
        words = tickets.buf.view(2, TICKET_HALF)[stale, ::TICKET_STRIDE]
        words.copy_(torch.arange(1, words.numel() + 1, device="cuda") % 3 + 1)
        for _ in range(2):
            out = torch.full_like(want, float("nan"))
            with torch.cuda.stream(stream):
                run(out)
            stream.synchronize()
            assert torch.equal(out.view(torch.int16), want.view(torch.int16))
        assert not tickets.buf.any(), "tickets not zero after complete launches"


@gpu
def test_flydsl_gemm_a8w8_blockscale_compiles_in_capture():
    # A split-K shape no other test compiles: its launcher is compiled, and its
    # stream's tickets built, inside the capture.
    if not ROUTES_INSIDE_CAPTURE:
        pytest.skip("tickets first built in a capture need torch >= 2.10")
    m, n, k, ps, plan = 20, 1088, 2048, False, split(4, 32)
    x, wq, xs, w_scale, ref = prepare(m, n, k, ps)
    name = kernelInstance(ps).name
    out = torch.full((m, n), float("nan"), dtype=BF16, device="cuda")
    graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    with torch.cuda.graph(graph, stream=stream):
        run_gemm_a8w8_blockscale(x, wq, xs, w_scale, out, name, ps, plan)
    for _ in range(2):
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert_matches(out, ref)


@gpu
@pytest.mark.parametrize("preshuffle_b", [False, True])
def test_flydsl_gemm_a8w8_blockscale_empty_batch(preshuffle_b):
    # M = 0 (an idle data-parallel rank) is supported and launches nothing,
    # directly and through the tuned op.
    n, k = 3392, 6144
    x = torch.empty(0, k, dtype=torch.float8_e4m3fn, device="cuda")
    w = torch.empty(n, k, dtype=torch.float8_e4m3fn, device="cuda")
    x_scale = torch.empty(0, k // 128, device="cuda")
    w_scale = torch.empty(-(-n // 128), k // 128, device="cuda")
    out = torch.empty(0, n, dtype=BF16, device="cuda")
    assert adapter.is_supported(x, w, out, preshuffle_b)
    name = kernelInstance(preshuffle_b).name
    got = run_gemm_a8w8_blockscale(x, w, x_scale, w_scale, out, name, preshuffle_b)
    assert got is out
    if preshuffle_b:
        got = aiter.gemm_a8w8_blockscale_bpreshuffle(x, w, x_scale, w_scale, BF16)
        assert got.shape == (0, n)


@gpu
def test_flydsl_gemm_a8w8_blockscale_x_scale_views():
    # Preshuffled B takes x_scale's [K/128, M] memory as contiguous bytes, or
    # as SGLang's (M, K/128) view with stride (1, M); other strided views fail.
    m, n, k = 100, 1344, 1024
    x, wq, xs, w_scale, ref = prepare(m, n, k, True)
    name = kernelInstance(True).name
    sglang_view = xs.view(k // 128, m).T
    assert sglang_view.stride() == (1, m)
    out = torch.empty(m, n, dtype=BF16, device="cuda")
    run_gemm_a8w8_blockscale(x, wq, sglang_view, w_scale, out, name, True)
    assert_matches(out, ref)
    strided = torch.empty(m, 2 * (k // 128), device="cuda")[:, ::2]
    with pytest.raises(ValueError, match="preshuffle x_scale"):
        run_gemm_a8w8_blockscale(x, wq, strided, w_scale, out, name, True)


@gpu
@pytest.mark.parametrize("preshuffle_b", [False, True])
def test_flydsl_gemm_a8w8_blockscale_strided_out(preshuffle_b):
    # A non-contiguous Out is written through a copy: its own columns only.
    m, n, k = 100, 1344, 1024
    x, wq, xs, w_scale, ref = prepare(m, n, k, preshuffle_b)
    name = kernelInstance(preshuffle_b).name
    buf = torch.full((m, n + 64), float("nan"), dtype=FP16, device="cuda")
    out = buf[:, :n]
    assert not out.is_contiguous()
    assert run_gemm_a8w8_blockscale(x, wq, xs, w_scale, out, name, preshuffle_b) is out
    assert buf[:, n:].isnan().all()
    assert_matches(out, ref)


# (tuned op, N, K, M values): MiMo's preshuffled QKV shape on its M grid
# (1, 4096, 65536), off it (3, 100, 4097, 20000), empty and past its last row;
# plain B at a tuned 5120x5120 shape, on and off its grid.
ROUTES = [
    (True, 3392, 6144, (0, 1, 3, 100, 4096, 4097, 20000, 65536, 65537)),
    (False, 5120, 5120, (100, 8000, 8192, 8193)),
]
# Rows of the MiMo and 5120x5120 tables that must stay FlyDSL, and the M past
# MiMo's last row, which has none.
ROUTE_FLYDSL = {(True, 1), (True, 4096), (True, 65536), (False, 8192)}
ROUTE_UNTUNED = {(True, 65537)}


@gpu
@pytest.mark.parametrize("preshuffle_b,n,k,ms", ROUTES)
def test_flydsl_gemm_a8w8_blockscale_tuned_routing(monkeypatch, preshuffle_b, n, k, ms):
    """The tuned ops run FlyDSL exactly where the shape's row says flydsl.

    The backends are replaced by recorders, so the test launches no kernel.
    FlyDSL's is_supported gate still runs."""
    calls = []

    def flydsl(XQ, WQ, x_scale, w_scale, Out, *args, **kwargs):
        calls.append("flydsl")
        return Out

    def other(XQ, WQ, *args, **kwargs):
        calls.append("other")
        return torch.empty(XQ.shape[0], WQ.shape[0], dtype=BF16, device=XQ.device)

    monkeypatch.setattr(adapter, "run_gemm_a8w8_blockscale", flydsl)
    for backend in (
        "gemm_a8w8_blockscale_ck",
        "gemm_a8w8_blockscale_cktile",
        "gemm_a8w8_blockscale_bpreshuffle_ck",
        "gemm_a8w8_blockscale_bpreshuffle_cktile",
        "gemm_a8w8_blockscale_bpreshuffle_asm",
        "_blockscale_triton",
    ):
        monkeypatch.setattr(gemm_op, backend, other)

    tuned_file = (
        AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE_FILE
        if preshuffle_b
        else AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_FILE
    )
    w = torch.empty(n, k, dtype=torch.float8_e4m3fn, device="cuda")
    w_scale = torch.ones(-(-n // 128), k // 128, device="cuda")
    for m in ms:
        x = torch.empty(m, k, dtype=torch.float8_e4m3fn, device="cuda")
        x_scale = torch.ones(m, k // 128, device="cuda")
        if preshuffle_b:
            x_scale = x_scale.T.contiguous().view(m, k // 128)
            op = aiter.gemm_a8w8_blockscale_bpreshuffle
        else:
            op = aiter.gemm_a8w8_blockscale
        calls.clear()
        op(x, w, x_scale, w_scale, BF16)
        row = gemm_op.get_CKGEMM_config(
            m, n, k, tuned_file, gfx="gfx950", cu_num=VALIDATED_CU_NUM
        )
        if (preshuffle_b, m) in ROUTE_FLYDSL:
            assert row is not None and row["libtype"] == "flydsl", (m, n, k)
        if (preshuffle_b, m) in ROUTE_UNTUNED:
            assert row is None, (m, n, k)
        want = row is not None and row["libtype"] == "flydsl"
        assert calls == ["flydsl" if want else "other"], (m, n, k, calls)


@pytest.mark.parametrize("cu_num", [128, 192])
def test_flydsl_gemm_a8w8_blockscale_rejects_unvalidated_cu_count(cu_num):
    ki = kernelInstance(False)
    assert kernel_fits_shape(ki, 256, 512, 256, "gfx950", VALIDATED_CU_NUM)
    assert not kernel_fits_shape(ki, 256, 512, 256, "gfx950", cu_num)


# (N, K) -> {M: (tile_m, tile_n, live_rows[, splits]), a plan, or a plan per
# preshuffle_b} at the MiMo shapes and the planner's edges: the skinny kernel
# up to M = 16 while its A reads stay small, then up to M = 128 live rows, split-K (narrow tiles whenever they split at M <= 64,
# or fill over half the CUs unsplit),
# short tiles while their grid fits one round of the CUs, then narrow tiles
# while 256x256 tiles fill at most half the CUs; past that, a mixed grid when
# the last round of full tiles is partial and fits one round of 256x128 tiles.
_MS = (1, 16, 17, 32, 33, 64, 65, 128, 129, 256, 512, 1024, 2048, 4096, 20464)
_PLAN_TABLE = {
    (3392, 6144): (
        skinny(8, 4, 1),
        skinny(8),
        *[(256, 128, 32, 8)] * 2,
        (256, 128, 64, 8),
        (256, 128, 64, 4),
        (256, 128, 128, 4),
        # M = 128: 32-row tiles beat its 2-split plan by 1.38x
        *[(32, 128, 32)] * 3,
        (64, 128, 64),
        (128, 128, 128),
        (256, 128, 256),
        (256, 256, 256),
        MIXED,
    ),
    (32768, 6144): (
        # Unsplit 256x128 tiles over all CUs; skinny on preshuffled B only
        {False: (256, 128, 32), True: skinny(8, 4, 1)},
        *[(256, 128, 32)] * 3,  # M = 16: 192 MiB of skinny A reads
        *[(256, 128, 64)] * 2,
        *[(256, 128, 128)] * 2,
        (256, 128, 256),
        (256, 128, 256),
        *[(256, 256, 256)] * 5,
    ),
    (6144, 16384): (
        # 16 K blocks a wave: skinny on preshuffled B only, A from global
        {False: (256, 128, 32, 4), True: skinny(8)},
        *[(256, 128, 32, 4)] * 3,
        *[(256, 128, 64, 4)] * 2,
        *[(256, 128, 128, 4)] * 2,
        # 128 K tiles: short tiles yield to the 4-split plan (1.15-1.50x)
        *[(256, 128, 256, 4)] * 2,
        (128, 128, 128),
        (256, 128, 256),
        *[(256, 256, 256)] * 3,
    ),
}


def _table_plan(entry, preshuffle_b):
    if isinstance(entry, dict):
        entry = entry[preshuffle_b]
    if isinstance(entry, (Plan, SkinnyPlan)):
        return entry
    tm, tn, rows, *splits = entry
    return Plan(tile_m=tm, tile_n=tn, live_rows=rows, splits=splits[0] if splits else 1)


# (M, N, K, preshuffle_b) -> plan
PLANS = [
    ((m, n, k, ps), _table_plan(entry, ps))
    for (n, k), entries in _PLAN_TABLE.items()
    for m, entry in zip(_MS, entries, strict=True)
    for ps in (False, True)
] + [
    ((131072, 128, 1024, False), FULL),  # N <= 128 is never narrow
    ((64, 128, 1024, True), live(64)),  # one K pair a split at most: no split
    ((64, 128, 8192, True), split(8, 64, 256)),  # N <= 128: full-width split
    ((32, 128, 8192, False), split(8, 32, 256)),
    ((200, 128, 4096, False), split(2, 256, 256)),
    ((17, 7168, 7168, False), split(4, 32)),  # 28 pairs: 4 splits, not 7 or 8
    ((96, 3392, 4096, True), split(4, 128)),  # budget allows 2 splits: raised to 4
    ((120, 3392, 6144, False), split(4, 128)),
    ((128, 3392, 8192, True), split(8, 128)),  # 64 K tiles at M 128: deep K
    ((136, 6144, 8192, False), split(4)),
    ((144, 3392, 8192, True), short(32)),  # under 0.45 K tiles a row
    ((128, 8192, 8192, True), short(32)),  # 4 splits fill every CU
    ((1, 7168, 7168, False), skinny(8, 7, 1)),  # the table's depth
    ((1, 8192, 7168, True), skinny(8, 4, 1)),
    ((16, 2048, 1024, False), skinny(8)),  # 128 16-column tiles
    ((16, 2032, 1024, False), split(4, 32)),  # 127 16-column tiles
    ((1, 2048, 36864, False), split(8, 32)),  # 36 K blocks a wave: too long
    ((4, 16384, 6144, False), skinny(8, 4, 4)),  # 24 MiB of A reads
    ((5, 16384, 6144, False), split(2, 32)),  # 30 MiB
    ((14, 16384, 4096, True), skinny(8)),  # 56 MiB
    ((15, 16384, 4096, True), split(2, 32)),  # 60 MiB
    ((8, 2048, 16384, True), skinny(8)),  # 16 MiB, 16 K blocks a wave
    ((9, 2048, 16384, True), split(8, 32)),  # 18 MiB
    ((1, 2048, 16384, False), split(8, 32)),  # plain B: over 8 K blocks a wave
    ((1, 16384, 1024, False), skinny(8, 4, 1)),  # 128 256x128 tiles
    ((1, 16512, 1024, False), split(1, 32)),  # plain B: 129, unsplit
    ((64, 17408, 4096, True), split(1, 64)),  # 136 256x128 tiles: unsplit
    ((64, 16384, 4096, True), split(2, 64)),  # 128: split
    ((64, 32896, 4096, True), live(64)),  # 257: not narrow
    ((256, 256, 256, False), m_blocks(2)),
    ((512, 512, 512, True), m_blocks(4)),
    ((256, 256, 256, True), short(32)),  # preshuffled B under 512x512 C
    ((17, 512, 1024, False), split(4, 32)),  # 8 K blocks: too long
    ((513, 512, 512, False), short(32)),
    ((19104, 3392, 6144, True), MIXED),
    ((16384, 3392, 6144, False), FULL),  # the narrow part would exceed one round
    ((20464, 3392, 2048, False), FULL),  # K < 4096
]


@pytest.mark.parametrize("shape,plan", PLANS)
def test_flydsl_gemm_a8w8_blockscale_plan(shape, plan):
    assert plan_gemm(*shape) == plan


def test_flydsl_gemm_a8w8_blockscale_plan_numpy_shape():
    """The tuners pass shapes read from CSVs as numpy integers."""
    for (m, n, k, ps), plan in PLANS:
        np_shape = (np.int64(m), np.int64(n), np.int64(k), np.bool_(ps))
        assert plan_gemm(*np_shape) == plan
        ki = kernelInstance(ps)
        assert kernel_fits_shape(ki, *np_shape[:3], "gfx950", 256) == (
            kernel_fits_shape(ki, m, n, k, "gfx950", 256)
        )


# Every M up to 1024 and the larger M the 63-shape and MiMo sets use.
PLAN_MS = (*range(1, 1025), 2048, 4096, 8192, 16384, 19104, 20464, 32768)


@pytest.mark.parametrize("preshuffle_b", [False, True])
def test_flydsl_gemm_a8w8_blockscale_plans_fit(preshuffle_b):
    """The planner keeps every plan within its kernel's variant and launch
    limits, which kernel_fits_shape checks per variant."""
    ns = (8, 16, 120, 128, 576, 1344, 2048, 3392, 4096, 6144, 7168, 32768)
    ks = (256, 512, 1024, 2048, 4096, 6144, 7168, 16384, 36864)
    for n in ns[preshuffle_b:]:
        for k in ks:
            for m in PLAN_MS:
                plan = plan_gemm(m, n, k, preshuffle_b)
                assert plan_fits(plan, m, n, k, preshuffle_b), (m, n, k, plan)


@pytest.mark.parametrize(
    "plan,shape",
    [
        (Plan(live_rows=64), (65, 4096, 4096)),  # live rows: one M tile
        (MIXED, (1024, 3392, 6144)),  # 56 tiles: no M tile fills a round
        (Plan(splits=8), (256, 8192, 256)),  # a K pair a split
        (Plan(splits=2), (256, 65536 + 256, 4096)),  # 257 tiles, 256 tickets
        (Plan(tile_m=64, live_rows=64), (64, 4096, 4096)),  # short tiles: 128 wide
        (skinny(8), (17, 2048, 1024)),  # 16 rows
        (skinny(8, a_rows=2), (3, 2048, 2048)),  # rows past the slice
        (skinny(4), (1, 2048, 1024)),  # 8 K blocks over 4 waves: ok ...
        (skinny(8), (1, 2048, 1536)),  # ... 12 over 8 is not
        (skinny(8), (16, 2**18, 8192)),  # B past i32
    ],
)
def test_flydsl_gemm_a8w8_blockscale_plan_fits_limits(plan, shape):
    fits = plan == skinny(4)
    assert plan_fits(plan, *shape, True) == fits


def _variant(n, k, preshuffle_b, plan):
    """The compiled kernel a plan selects: it depends on N, K and B, not on M."""
    if isinstance(plan, SkinnyPlan):
        return ("skinny", preshuffle_b, plan)
    return ("tile", preshuffle_b, tile_variant(n, k, preshuffle_b, plan))


def _tuned_flydsl_rows():
    """(M, N, K, preshuffle_b) of every FlyDSL blockscale row in the tuned CSVs."""
    configs = os.path.join(os.path.dirname(aiter.__file__), "configs")
    rows = set()
    for path in glob.glob(os.path.join(configs, "**", "*.csv"), recursive=True):
        df = pd.read_csv(path)
        if not {"M", "N", "K", "kernelName"} <= set(df.columns):
            continue
        df = df[df["kernelName"].astype(str).str.startswith("flydsl_blockscale_8w_")]
        for m, n, k, name in zip(df.M, df.N, df.K, df.kernelName):
            rows.add((int(m), int(n), int(k), name.endswith("_ps1")))
    return rows


def test_flydsl_gemm_a8w8_blockscale_cases_cover_tuned_variants():
    """Every kernel variant a tuned row runs is one CASES checks."""
    tested = {_variant(n, k, ps, plan) for _, n, k, ps, _, plan in CASES}
    missing = {}
    for m, n, k, ps in sorted(_tuned_flydsl_rows()):
        variant = _variant(n, k, ps, plan_gemm(m, n, k, ps))
        if variant not in tested:
            missing.setdefault(variant, (m, n, k, ps))
    assert not missing, f"untested variants of tuned rows: {list(missing.values())}"


@pytest.mark.parametrize(
    "n,k,ps,low,high",
    [
        (3392, 6144, True, 1, 600),
        (3392, 6144, False, 16, 20464),
        (32768, 6144, True, 1, 4096),
        (6144, 16384, True, 2, 512),
    ],
)
def test_flydsl_gemm_a8w8_blockscale_aot_probe_sizes(n, k, ps, low, high):
    """AOT replay compiles a row's ends and probe_sizes(): every plan over
    (low, high], each at its first M."""
    # Importing the AOT module merges every tuned-config table.
    from aiter.aot.flydsl.gemm import probe_sizes

    job = {"kernel_name": kernelInstance(ps).name, "n": n, "k": k, "m": high}
    sizes = probe_sizes(job, low)
    first = {}
    for m in range(low, high + 1):
        first.setdefault(plan_gemm(m, n, k, ps), m)
    ends = {plan_gemm(low, n, k, ps), plan_gemm(high, n, k, ps)}
    assert sizes == sorted(m for plan, m in first.items() if plan not in ends)
    assert len(sizes) >= 2
    assert probe_sizes({**job, "kernel_name": "a8w8_blockscale_ck"}, low) == []


# (N, K) of the resource test: the full and half-N bodies of N=3392's tail with
# both ScaleA layouts (K=256, K=512), N <= 128 with and without the rotated K
# walk (K=256, K=1024), every plan of the MiMo QKV shape (mixed grids,
# split-K and the skinny kernel included), the full-width split-K bodies
# (N=128, K=8192), the skinny kernel's 7-block depth (N=K=7168) and its
# 16x16 C blocks (N=K=512).
RESOURCE_NK = (
    (3392, 256),
    (3392, 512),
    (128, 256),
    (128, 1024),
    (3392, 6144),
    (128, 8192),
    (7168, 7168),
    (512, 512),
    (8, 2048),  # plain B only; split-K's pending ScaleB vs. partial stores
)


def plan_ms(n, k, preshuffle_b):
    """The smallest M of every plan the planner picks over PLAN_MS."""
    first = {}
    for m in PLAN_MS:
        first.setdefault(plan_gemm(m, n, k, preshuffle_b), m)
    return sorted(first.values())


# Compiles each (N, K, layout, dtype, plan) with the GPUs hidden and dumps its
# final ISA. argv: dump root, then N:K:preshuffle_b:M,M,... per (N, K, layout).
_DUMP_SCRIPT = textwrap.dedent("""
    import os, sys, torch
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.gemm_a8w8_blockscale import _compile_gemm, _plan_key
    from aiter.ops.flydsl.gemm_tune.flydsl_gemm_a8w8_blockscale_common import (
        kernelInstance,
    )
    from aiter.ops.flydsl.kernels.blockscale_8wave.plan import plan_gemm

    root = sys.argv[1]
    for spec in sys.argv[2:]:
        n, k, ps, ms = spec.split(":")
        n, k, ps = int(n), int(k), ps == "1"
        for m in map(int, ms.split(",")):
            plan = plan_gemm(m, n, k, ps)
            for dt in (torch.bfloat16, torch.float16):
                os.environ["FLYDSL_DUMP_DIR"] = os.path.join(
                    root, f"n{n}_k{k}_ps{ps}_{dt}_m{m}"
                )
                launch = _compile_gemm(
                    n,
                    k,
                    kernelInstance(ps).name,
                    torch.device("cuda", 0),
                    dt,
                    _plan_key(plan),
                )
                out_type = fx.BFloat16 if dt == torch.bfloat16 else fx.Float16
                split_args = []
                if getattr(plan, "splits", 1) > 1:
                    split_args = [
                        flyc.from_c_void_p(fx.Float32, 0),
                        flyc.from_c_void_p(fx.Int32, 0),
                        0,
                    ]
                launch(
                    flyc.from_c_void_p(fx.Uint8, 0),
                    flyc.from_c_void_p(fx.Uint8, 0),
                    flyc.from_c_void_p(out_type, 0),
                    flyc.from_c_void_p(fx.Float32, 0),
                    flyc.from_c_void_p(fx.Float32, 0),
                    m,
                    *split_args,
                    fx.Stream(None),
                )
    """)


_LABEL = re.compile(r"^(\.?L\w+):")
_SGPRS = re.compile(r"\bs\[(\d+):(\d+)\]|\bs(\d+)\b")


def _sgprs(text):
    regs = set()
    for lo, hi, one in _SGPRS.findall(text):
        regs.update(range(int(lo), int(hi) + 1) if lo else (int(one),))
    return regs


def scale_b_hazards(isa):
    """Uses of an inline-asm s_buffer_load's SGPRs before its lgkmcnt(0).

    LLVM counts no lgkmcnt for the inline-asm ScaleB loads, so the kernel
    places their waits by hand. Scalar loads can return out of order, so only
    lgkmcnt(0) retires one. Any mention of a destination SGPR (a read, or a
    write the load can still overwrite) on some path between the load and that
    wait is a hazard, loop back edges included. Returns (line, instruction).
    """
    blocks, labels, in_asm = [[]], {}, False
    for no, raw in enumerate(isa.splitlines(), 1):
        line = raw.strip()
        if line.startswith(";;#ASMSTART"):
            in_asm = True
        elif line.startswith(";;#ASMEND"):
            in_asm = False
        label = _LABEL.match(line)
        if label:
            labels[label.group(1)] = len(blocks)
            blocks.append([])
            continue
        code = line.split(";", 1)[0].strip()
        if not code or code.startswith("."):
            continue
        blocks[-1].append((no, code, in_asm))
        op = code.split()[0]
        if op in ("s_branch", "s_endpgm", "s_setpc_b64") or op.startswith("s_cbranch"):
            blocks.append([])
    succs = []
    for i, block in enumerate(blocks):
        op, target = (block[-1][1].split() + [""])[:2] if block else ("", "")
        nxt = [] if op in ("s_branch", "s_endpgm", "s_setpc_b64") else [i + 1]
        if op.startswith(("s_branch", "s_cbranch")):
            nxt.append(labels[target])
        succs.append([s for s in nxt if s < len(blocks)])

    def run(i, pending, found):
        pending = set(pending)
        for no, code, in_asm in blocks[i]:
            op = code.split()[0]
            if op == "s_waitcnt" and "lgkmcnt(0)" in code:
                pending.clear()
                continue
            regs = _sgprs(code.split(None, 1)[1] if " " in code else "")
            if regs & pending:
                found.add((no, code))
            if in_asm and op.startswith("s_buffer_load"):
                pending |= _sgprs(code.split(None, 1)[1].split(",")[0])
        return pending

    entry = [set() for _ in blocks]
    work, seen, found = [0], {0}, set()
    while work:
        i = work.pop()
        out = run(i, entry[i], found)
        for s in succs[i]:
            if s not in seen or not out <= entry[s]:
                seen.add(s)
                entry[s] |= out
                work.append(s)
    return sorted(found)


def test_flydsl_gemm_a8w8_blockscale_scale_b_hazard_screen():
    load = ";;#ASMSTART\n s_buffer_load_dword s4, s[0:3], s8\n ;;#ASMEND\n"
    use = " v_mul_f32 v1, s4, v2\n"
    wait = " s_waitcnt lgkmcnt(0)\n"
    assert scale_b_hazards(load + wait + use) == []
    assert scale_b_hazards(load + use) == [(4, "v_mul_f32 v1, s4, v2")]
    # Only lgkmcnt(0): another scalar load can return first.
    assert scale_b_hazards(load + " s_waitcnt lgkmcnt(1)\n" + use)
    # A write of the SGPR before the wait: the load can still land on it.
    assert scale_b_hazards(load + " s_mov_b32 s4, 0\n" + wait)
    # s[4:5] covers s4; s40 does not.
    assert scale_b_hazards(load + " s_add_u32 s[4:5], s[6:7], 1\n")
    assert scale_b_hazards(load + " s_mov_b32 s40, 0\n") == []
    # LLVM's own scalar loads are LLVM's to wait for.
    assert scale_b_hazards(" s_load_dword s4, s[0:1], 0x0\n" + use) == []
    # A load issued at the end of a loop body reaches the top of the next trip.
    loop = ".LBB0_1:\n" + use + wait + load + " s_cbranch_scc1 .LBB0_1\n" + wait
    assert scale_b_hazards(loop) == [(2, "v_mul_f32 v1, s4, v2")]
    # ... unless the branch is not taken back.
    assert scale_b_hazards(loop.replace("s_cbranch_scc1 .LBB0_1", "s_nop 0")) == []


def test_flydsl_gemm_a8w8_blockscale_resources(tmp_path):
    pytest.importorskip("flydsl")
    specs = {
        (n, k, ps): plan_ms(n, k, ps)
        for n, k in RESOURCE_NK
        for ps in (0, 1)
        if n % 16 == 0 or not ps
    }
    env = dict(
        os.environ,
        FLYDSL_GPU_ARCH="gfx950",
        FLYDSL_RUNTIME_ENABLE_CACHE="0",
        FLYDSL_DEBUG_DUMP_ASM="1",
        COMPILE_ONLY="1",
        HIP_VISIBLE_DEVICES="99",
        CUDA_VISIBLE_DEVICES="99",
        ROCR_VISIBLE_DEVICES="99",
    )
    subprocess.run(
        [sys.executable, "-c", _DUMP_SCRIPT, str(tmp_path)]
        + [
            f"{n}:{k}:{ps}:{','.join(map(str, ms))}" for (n, k, ps), ms in specs.items()
        ],
        env=env,
        check=True,
    )
    configs = sorted(p for p in tmp_path.iterdir() if p.is_dir())
    assert len(configs) == 2 * sum(map(len, specs.values()))
    for config in configs:
        (isa,) = config.rglob("*final_isa.s")
        text = isa.read_text()
        meta = {
            key: int(value)
            for key, value in re.findall(r"^\s+\.(\w+):\s+(\d+)$", text, re.MULTILINE)
        }
        assert scale_b_hazards(text) == [], config.name
        # An 8-wave workgroup puts two waves on each SIMD, leaving each wave at
        # most 256 of the SIMD's 512 VGPRs.
        assert meta["vgpr_count"] <= 256, (config.name, meta)
        assert meta["private_segment_fixed_size"] == 0, (config.name, meta)
        assert meta["vgpr_spill_count"] == 0, (config.name, meta)
        assert meta["sgpr_spill_count"] == 0, (config.name, meta)
        assert meta["group_segment_fixed_size"] <= 160 * 1024, (config.name, meta)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
