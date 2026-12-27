# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""CPU tests of the IOD-placed MoE weight layout (aiter.ops.flydsl.iod_locality):
a numpy model of the placement and of the kernels' tile reads and schedule."""

import numpy as np
import pytest

from aiter.ops.flydsl import iod_locality as il

# Per-expert (N, K) of the gfx1250 tuned MXFP4 MoE stages that have a layout:
# DSv4 / DSR1 / gpt-oss / Kimi K3 / Qwen3.8 / MiniMax M3, stage 1 then 2.
SHAPES = [
    (4608, 5120),
    (5120, 2304),
    (4096, 7168),
    (7168, 2048),
    (6144, 3072),
    (3072, 3072),
    (3584, 3072),
    (1280, 2560),
    (2560, 640),
    (6144, 6144),
    (6144, 768),
]
# Tuned tile_n x tile_k of those tables that read the layout.
TILES = [
    (64, 256),
    (64, 512),
    (64, 1024),
    (128, 128),
    (128, 256),
    (128, 512),
    (256, 128),
    (256, 256),
    (256, 512),
    (512, 128),
    (512, 256),
    (512, 512),
]


def _place_np(w, s, lay, b_phase, b_q0, s_phase, s_q0):
    """numpy model of ``iod_locality._place``."""
    E, NC, KA = lay.E, lay.NC, lay.KA
    order = lay.order()
    b = w.reshape(E, NC, il.ROWS, KA, il.ROW_B).transpose(0, 1, 3, 2, 4)
    b = b.reshape(-1, il.GRAN)
    sc = s.reshape(E, NC, il.SUPERS, KA, il.SC_ROW_B).transpose(0, 1, 3, 2, 4)
    sc = sc.reshape(-1, il.SC_UNIT)
    out_b = np.empty_like(w).reshape(-1, il.GRAN)
    out_s = np.empty_like(s).reshape(-1, il.GRAN)
    for dst, units, ph, q0 in (
        (out_b, b[order], b_phase, b_q0),
        (out_s, sc[order].reshape(2, -1, il.GRAN), s_phase, s_q0),
    ):
        g = np.arange(units.shape[1])
        for d in range(2):
            dst[2 * g + il.granule_bit(d, g, ph, q0)] = units[d]
    return out_b.reshape(w.shape), out_s.reshape(s.shape)


def _load_tile(pb, ps, tab, e, n0, k0, tile_n, tile_k):
    """A kernel's LDS image of one tile read from the placed layout: B
    [tile_k/128, tile_n/16, 1 KiB] and scales [tile_k/128, tile_n/32, 128 B],
    k-block major, and the domains its units came from."""
    flat_b, flat_s = pb.reshape(-1), ps.reshape(-1)
    kb = tile_k // il.UNIT_K
    rows_c = min(tile_n, il.UNIT_N) // 16
    r0 = (n0 % il.UNIT_N) // 16
    b = np.empty((kb, tile_n // 16, il.ROW_B), dtype=np.uint8)
    sc = np.empty((kb, tile_n // 32, il.SC_ROW_B), dtype=np.uint8)
    doms = []
    for cp in range(max(1, tile_n // il.UNIT_N)):
        c = n0 // il.UNIT_N + cp
        for i in range(kb):
            d, bo, so = il.unit_offsets(tab[e, c], k0 // il.UNIT_K + i)
            doms.append(d)
            bo += r0 * il.ROW_B
            so += (r0 // 2) * il.SC_ROW_B
            b[i, cp * rows_c : (cp + 1) * rows_c] = flat_b[
                bo : bo + rows_c * il.ROW_B
            ].reshape(rows_c, il.ROW_B)
            sc[i, cp * rows_c // 2 : (cp + 1) * rows_c // 2] = flat_s[
                so : so + rows_c // 2 * il.SC_ROW_B
            ].reshape(rows_c // 2, il.SC_ROW_B)
    return b, sc, doms


def _src_tile(w, s, e, n0, k0, tile_n, tile_k):
    """The same LDS image cut from the unplaced shuffled weight and scales."""
    kb = tile_k // il.UNIT_K
    b = w[e, n0 // 16 : (n0 + tile_n) // 16, k0 * 8 : (k0 + tile_k) * 8]
    b = b.reshape(tile_n // 16, kb, il.ROW_B).transpose(1, 0, 2)
    sc = s[e, n0 // 32 : (n0 + tile_n) // 32, k0 : k0 + tile_k]
    sc = sc.reshape(tile_n // 32, kb, il.SC_ROW_B).transpose(1, 0, 2)
    return b, sc


def _phases(nbytes, q0, rng):
    pages = -(-(q0 * 2 * il.GRAN + nbytes) // il.PAGE)
    return rng.integers(0, 2, size=pages).astype(np.int64)


def _home(byte_off, q0, phase):
    a = q0 * 2 * il.GRAN + np.asarray(byte_off, dtype=np.int64)
    return ((a >> 14) ^ (a >> 17) ^ (a >> 20) ^ phase[a >> 21]) & 1


def _placed(N, K, seed, group=il.GROUP):
    E = next(E for E in range(2, 65) if il.fits(E, N, K))
    rng = np.random.default_rng(seed)
    w = rng.integers(0, 256, size=(E, N // 16, K * 8), dtype=np.uint8)
    s = rng.integers(0, 256, size=(E, N // 32, K), dtype=np.uint8)
    bq0, sq0 = (int(x) for x in rng.integers(0, il.PAIRS_PER_PAGE, size=2))
    ph = (_phases(w.size, bq0, rng), bq0, _phases(s.size, sq0, rng), sq0)
    lay = il.Layout(E, N, K, group)
    pb, ps = _place_np(w, s, lay, *ph)
    return w, s, lay, pb, ps, il.table(lay, *ph), ph


@pytest.mark.parametrize("group", [1, 2, 4, 8])
def test_column_domains_balance(group):
    for nc in range(1, 41):
        dom = il.column_domains(nc, group)
        assert int((dom == 0).sum()) == int((dom == 1).sum()), (nc, group, dom)
        assert int((dom < 0).sum()) == nc % 2
        if nc % (2 * group) == 0:
            assert (dom == (np.arange(nc) // group) % 2).all()


@pytest.mark.parametrize("N,K", SHAPES)
@pytest.mark.parametrize("group", [2, 4])
def test_every_unit_homed_on_its_domain(N, K, group):
    w, s, lay, _, _, tab, (bph, bq0, sph, sq0) = _placed(N, K, N + K + group, group)
    seen_b, seen_s = set(), set()
    for e in range(lay.E):
        for c in range(lay.NC):
            for a in range(lay.KA):
                d, bo, so = il.unit_offsets(tab[e, c], a)
                assert d == lay.dom[e, c, a]
                assert _home(bo, bq0, bph) == d and _home(so, sq0, sph) == d
                seen_b.add(bo)
                seen_s.add(so)
    assert len(seen_b) == w.size // il.GRAN
    assert len(seen_s) == s.size // il.SC_UNIT


@pytest.mark.parametrize("N,K", SHAPES)
def test_every_tuned_tile_reads_back(N, K):
    w, s, lay, pb, ps, tab, _ = _placed(N, K, N * 7 + K)
    rng = np.random.default_rng(N ^ K)
    for tn, tk in TILES:
        assert il.readable(tn, tk)
        if N % tn or K % tk:
            continue
        for e in range(lay.E):
            n_tiles, k_tiles = N // tn, K // tk
            ns = range(n_tiles) if n_tiles <= 24 else rng.choice(n_tiles, 24, False)
            for nt in ns:
                kt = int(rng.integers(0, k_tiles))
                b, sc, _ = _load_tile(pb, ps, tab, e, nt * tn, kt * tk, tn, tk)
                rb, rs = _src_tile(w, s, e, nt * tn, kt * tk, tn, tk)
                assert np.array_equal(b, rb), (tn, tk, e, nt, kt)
                assert np.array_equal(sc, rs), (tn, tk, e, nt, kt)


def _ternary(c, a, b):
    return a if c else b


@pytest.mark.parametrize("N", [1280, 2560, 3584, 4096, 4608, 5120, 6144, 7168])
def test_schedule_covers_every_task_once(N):
    nc_dom = il.column_domains(N // il.UNIT_N)
    for tn in (64, 128, 256, 512):
        for cn in (1, 2, 3, 4):
            nt = N // tn
            if nt % cn:
                continue
            if not il.schedule_fits(tn, cn):
                assert cn == 3 and tn < 512, (tn, cn)
                continue
            run = il.schedule_run(tn, cn)
            for n_mu in (1, 2, 3, 7):
                seen, local = [], 0
                for d in range(2):
                    _, _, tasks = il.domain_tile(0, d, n_mu, nt, run, cn, _ternary)
                    for t in range(tasks):
                        mu, n, _ = il.domain_tile(t, d, n_mu, nt, run, cn, _ternary)
                        assert 0 <= mu < n_mu and n % cn == 0 and 0 <= n < nt
                        seen.append((mu, n))
                        cols = range(n * tn // 256, ((n + cn) * tn - 1) // 256 + 1)
                        local += all(nc_dom[c] == d for c in cols)
                assert sorted(seen) == [
                    (m, n) for m in range(n_mu) for n in range(0, nt, cn)
                ], (N, tn, cn, n_mu)
                # Every cluster within one run of the layout reads its domain.
                if run * tn <= il.GROUP * il.UNIT_N and N % (2 * il.GROUP * 256) == 0:
                    assert local == len(seen)


def test_production_expert_counts_fit():
    # EP4 per-rank expert counts of the tuned models.
    for (N, K), E in [
        ((4608, 5120), 96),
        ((5120, 2304), 96),
        ((4096, 7168), 64),
        ((7168, 2048), 64),
        ((6144, 3072), 32),
        ((3584, 3072), 112),
    ]:
        assert il.fits(E, N, K), (N, K, E)


def test_unsupported():
    assert not il.supported(1152, 5120)  # 4.5 columns
    assert not il.supported(4096, 8320)  # 65 k-blocks
    assert il.supported(1280, 2560) and il.supported(2560, 640)
    assert not il.supported(1280, 640)  # split column, 5 k-blocks
    assert not il.readable(384, 128) and not il.readable(256, 64)


@pytest.mark.parametrize("ka", [1, 2, 3, 5, 6])
@pytest.mark.parametrize("nc", range(1, 33))
def test_supported_shapes_balance(nc, ka):
    N, K = nc * il.UNIT_N, ka * il.UNIT_K
    if il.supported(N, K):
        il.Layout(2 * il.SC_PER_GRAN, N, K)
