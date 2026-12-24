# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU checks for the gfx1250 TP4 ticket stream and mirrored weight reads."""

from pathlib import Path

import pytest
import torch

# The parent aiter.ops.flydsl package imports the GPU compiler on initialization.
with pytest.MonkeyPatch.context() as paths:
    paths.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "aiter/ops/flydsl/kernels")
    )
    from mega_moe_tp_1250 import schedule, weights


def test_live_dispatch_and_capacity():
    assert schedule.TOKENS == (8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 256)
    for t in (0, 1, 9, 160, 255, 257):
        with pytest.raises(ValueError):
            schedule.plan(t)
    for mirrored in (False, True):
        plans = {schedule.plan(t, mirrored) for t in schedule.TOKENS}
        assert len(plans) == 8
        for t in schedule.TOKENS:
            plan = schedule.plan(t, mirrored)
            assert plan.lds_bytes <= 160 * 1024
            assert plan.up.chunked == (t == 8)
            assert plan.shared_up.split == (2 if t == 8 else 1)
            assert plan.up.mirror == (mirrored and t != 8)
            assert plan.down.mirror == (mirrored and t >= 64)
            assert plan.slot_words == (t // 8 if t <= 32 else 0)
            assert plan.hist_unroll * schedule.THREADS >= t * schedule.TOPK
            assert plan.down.n == (
                768 if t in (16, 40, 48, 56) else 512 if t < 64 else 1024
            )


def _check_order(work, rows, up, down):
    pending = [set(range(up)) for _ in range(rows)]
    outputs = [set(range(down)) for _ in range(rows)]
    for producer, row, column in work:
        assert 0 <= row < rows
        if not producer:
            assert not pending[row], (row, column)
        # Removing a missing column also catches duplicate tickets.
        (pending if producer else outputs)[row].remove(column)
    assert not any(pending) and not any(outputs)


def _routed(plan, tiles, pool):
    up, down = plan.up.columns, plan.down.columns
    stripe = 1 if plan.down.n == 768 else 1024 // plan.down.n
    n1, total = tiles * up, tiles * (up + down)
    grid = schedule.CTAS
    gap = schedule.rejoin_gap(tiles, up, total, pool) if plan.delay else 0
    # Only a suffix of first-round consumers can move to the next round.
    first = max(grid - pool, n1)
    can_delay = plan.delay and tiles < schedule.LEAD + schedule.STRIP
    assert gap == (grid - first if can_delay and first < min(total, grid) else 0)
    seqs = sorted(
        seq
        for b in range(grid)
        for seq in range(b + (grid if b >= grid - gap else 0), total + gap, grid)
    )
    tickets = [seq if seq < grid else seq - gap for seq in seqs]
    assert tickets == list(range(total))
    jobs = [schedule.routed_ticket(k, tiles, up, stripe) for k in tickets]

    # After the lead, each complete producer strip releases one FC2 strip.
    expected, next_down = [], n1
    for start in range(0, tiles, schedule.STRIP):
        end = min(tiles, start + schedule.STRIP)
        expected.extend(range(start * up, end * up))
        if start >= schedule.LEAD and end - start == schedule.STRIP:
            stop = next_down + schedule.STRIP * stripe
            expected.extend(range(next_down, stop))
            next_down = stop
    expected.extend(range(next_down, total))
    assert jobs == expected
    for job in jobs:
        if job < n1:
            yield True, *schedule.tile_mn(job, tiles, up)
        elif plan.down.n == 768:
            yield False, *schedule.tile_mn(job - n1, tiles, 8)
        else:
            col, rest = divmod(job - n1, tiles * stripe)
            row, sub = schedule.tile_mn(rest, tiles, stripe)
            yield False, row, col * stripe + sub


@pytest.mark.parametrize(
    "tokens", [8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 256]
)
def test_ticket_order_and_shared_rejoin(tokens):
    plan = schedule.plan(tokens)
    assert plan.delay == (tokens <= 32 or tokens > 64)
    rows = (tokens + schedule.SHARED_M - 1) // schedule.SHARED_M
    up, down = plan.shared_up.columns, plan.shared_down.columns
    n1, total = rows * up, rows * (up + down)
    pool = min(total, plan.shared_pool)
    shared = sorted(j for b in range(pool) for j in range(b, total, pool))
    work = ((j < n1, j % rows, (j if j < n1 else j - n1) // rows) for j in shared)
    _check_order(work, rows, up, down)

    # Include empty routing, skewed experts, and every possible strip tail.
    routes = tokens * schedule.TOPK
    padded = routes + schedule.EXPERTS * (schedule.M - 1)
    for tiles in range(min(routes, padded // schedule.M) + 1):
        _check_order(
            _routed(plan, tiles, pool), tiles, plan.up.columns, plan.down.columns
        )


@pytest.mark.parametrize("columns", [1, 2, 3, 6, 8])
def test_short_strip_has_no_padding(columns):
    full = schedule.STRIP
    for tiles in range(full, 2 * full):
        expected = [(m, n) for n in range(columns) for m in range(full)]
        expected.extend((m, n) for m in range(full, tiles) for n in range(columns))
        assert [
            schedule.tile_mn(i, tiles, columns) for i in range(tiles * columns)
        ] == expected


@pytest.mark.parametrize(
    "tokens,up,n,k_size",
    [(16, True, 256, 256), (64, True, 512, 128), (64, False, 1024, 128)],
)
def test_mirrored_weight_bytes(tokens, up, n, k_size):
    plan = schedule.plan(tokens, mirror=True)
    tile = plan.up if up else plan.down
    assert tile.mirror and (tile.n, tile.k) == (n, k_size)
    joined = tile.k == 256
    # Two physical panels suffice to check the panel stride and both N256 halves.
    panels = 4 if joined else 2
    steps = (schedule.HIDDEN if up else schedule.INTER) // tile.k
    cells = tile.n // (16 * tile.owners)
    shape = (panels, tile.owners, cells, steps, tile.k // 128, 1024)
    src = torch.randint(
        256, shape, dtype=torch.uint8, generator=torch.Generator().manual_seed(1250)
    )
    dst = torch.empty(2 * src.numel(), dtype=torch.uint8)
    weights.place(src, dst, up)
    phase = [1 - i % 2 for i in range(weights.payload_bytes(up) // weights.PAGE)]
    masks = weights.masks(phase, up).tolist()
    rows, width, stride = weights.box(up, joined)
    for panel in range(panels):
        mask = masks[panel // 2 if joined else panel]
        for wave in range(tile.owners):
            base = weights.wave_base(up, joined, panel, wave)
            for k in range(steps):
                # Each K128 slice contains the wave's consecutive N16 cells.
                ref = src[panel, wave, :, k].transpose(0, 1).reshape(rows, width)
                for domain in (0, 1):
                    offset = base + weights.stage_offset(up, joined, mask ^ -domain, k)
                    got = dst.as_strided((rows, width), (stride, 1), offset)
                    assert torch.equal(got, ref)
                    for r in range(rows):
                        addr = offset + r * stride
                        home = (addr >> 14) ^ (addr >> 17) ^ (addr >> 20)
                        assert (home ^ phase[addr // weights.PAGE]) & 1 == domain


def test_t8_chunk_fifo():
    tile = schedule.plan(8).up
    assert tile.chunked
    steps = schedule.HIDDEN // tile.k
    ring, panels = list(range(tile.depth)), [0, None]
    # Each FIFO entry represents two transfers: data followed by its scales.
    fifo = [("B", 0), ("A", 0)] + [("B", k) for k in ring[1:]]
    for k in range(steps):
        chunk, phase = divmod(k, schedule.CHUNK_K // tile.k)
        last = chunk == schedule.CHUNKS - 1
        assert ring[k % tile.depth] == k and panels[chunk % 2] == chunk
        needed = max(fifo.index(("A", chunk)), fifo.index(("B", k))) + 1
        assert schedule.chunk_wait(phase, last) == 2 * (len(fifo) - needed)
        if phase == 0 and not last:
            panels[(chunk + 1) % 2] = chunk + 1
            fifo.append(("A", chunk + 1))
        if k + tile.depth < steps:
            ring[k % tile.depth] = k + tile.depth
            fifo.append(("B", k + tile.depth))
