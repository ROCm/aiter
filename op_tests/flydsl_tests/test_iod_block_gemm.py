# SPDX-License-Identifier: MIT
"""Host checks for the 32x32 scale compute reader and persistent prefetch."""

import pytest
import torch

from aiter.ops.flydsl.iod_gemm import (
    BATCH_LAYOUTS,
    BLOCK_LAYOUTS,
    GRAN,
    LAYOUT_KIND,
    PAGE,
    check_layout,
    coords,
    extra_q,
    layout_indices,
    place,
    storage_size,
    tail_first_col,
    transpose_k4,
)


@pytest.mark.parametrize("rotation", range(8))
def test_m768_tail_first(rotation):
    columns = [
        tail_first_col(i, rotation, lambda c, a, b: a if c else b) for i in range(50)
    ]
    assert columns[:2] == [48, 49]
    assert sorted(columns) == list(range(50))
    for cid, col in enumerate(columns[2:], 2):
        assert col // 8 == (cid - 2) // 8
        lane = (cid + rotation) % 8
        assert col % 8 == (lane if lane < 4 else lane ^ 1)


@pytest.mark.parametrize("n,k", sorted(BLOCK_LAYOUTS))
@pytest.mark.parametrize("seed", [1, 7, 31])
def test_compute_stage(n, k, seed):
    unit, stripe = BLOCK_LAYOUTS[n, k]
    width = GRAN // unit
    col = torch.arange(0, n, width)[:, None]
    stride = 2 if unit == 128 else 8
    q = extra_q(col, k, unit, stripe) + torch.arange(k // unit) * stride
    phase = torch.randint(0, 2, (128,), generator=torch.Generator().manual_seed(seed))
    domain = (col // stripe) & 1
    g = 2 * q + ((domain ^ (q >> 2) ^ (q >> 5) ^ phase[q >> 6]) & 1)
    assert g.unique().numel() == g.numel()
    assert (((g ^ (g >> 3) ^ (g >> 6) ^ phase[g >> 7]) & 1) == domain).all()
    if k == 6144:
        assert (q >> 6).max() > 63
    if k == 8192:
        # 128x512 B tile: two 64-column granules from each 256-K panel.
        tile = g.reshape(n // 128, 2, k // 512, 2).transpose(1, 2)
        assert (tile.diff(dim=2) == 2).all()
        assert (tile.diff(dim=3) == 16).all()
    if k == 5120:
        if unit < 1024:
            assert (g.reshape(n // width, -1, 1024 // unit).diff(dim=2) == 16).all()
        if unit > 256:
            assert (g.reshape(n // 64, 64 // width, -1).diff(dim=1) == 2).all()
            return
    # Each TDM traverses a 256-column tile in 32 KiB steps, including
    # across the two 128-K panels when KPAIR is two.
    stages = g.reshape(n // 256, 256 // width, k // unit).transpose(1, 2)
    for length in (128, 256) if unit == 128 else (256,):
        block = stages.reshape(n // 256, k // length, -1)
        assert (block.diff(dim=2) == 2).all()


@pytest.mark.parametrize("shape", [*BLOCK_LAYOUTS, *BATCH_LAYOUTS])
@pytest.mark.parametrize("first_page", [0, 3, 31, 61])
def test_contiguous_layout(shape, first_page):
    batch = 1 if len(shape) == 2 else shape[0]
    n, k = shape[-2:]
    unit, stripe = (BLOCK_LAYOUTS if batch == 1 else BATCH_LAYOUTS)[shape]
    low, high, index = layout_indices(
        (n, k), unit, stripe, first_page=first_page, batch=batch
    )
    pages = storage_size(batch * n, k, stripe) // PAGE
    mask = (low & ((1 << 64) - 1)) | (high << 64)
    assert mask.bit_length() <= pages
    for page in range(pages):
        addr = (page + first_page) * PAGE
        assert (mask >> page) & 1 == ((addr >> 23) ^ (addr >> 26) ^ 1) & 1
    # Check every panel against the full byte-address hash, independently
    # of the reader's compressed phase masks, including pages above 63.
    addr = index.view(-1, k // unit) * GRAN + first_page * PAGE
    domain = (
        (addr >> 14) ^ (addr >> 17) ^ (addr >> 20) ^ (addr >> 23) ^ (addr >> 26) ^ 1
    ) & 1
    col = torch.arange(0, batch * n, GRAN // unit)[:, None]
    assert (domain == (col // stripe) % 2).all()


@pytest.mark.parametrize("n,k", [(1792, 5120), (5120, 8192)])
def test_k4_layout(monkeypatch, n, k):
    unit, stripe = 256, BLOCK_LAYOUTS[n, k][1]
    monkeypatch.setitem(LAYOUT_KIND, (n, k), "k4")
    mask, _, index = layout_indices((n, k), unit, stripe, first_page=3)
    g = index.view(n // 64, k // unit)
    assert torch.equal(transpose_k4(transpose_k4(g >> 1)), g >> 1)
    domain = (torch.arange(n // 64) * 64 // stripe)[:, None] & 1
    assert (((g ^ (g >> 3) ^ (g >> 6) ^ (mask >> (g >> 7))) & 1) == domain).all()
    assert (g.view(-1, 4).diff(dim=1) == 2).all()
    assert (g.view(n // 256, 4, -1).diff(dim=1) == 16).all()


@pytest.mark.parametrize("n,k", [(1792, 5120), (5120, 8192)])
def test_rotate_pairs(monkeypatch, n, k):
    stripe = BLOCK_LAYOUTS[n, k][1]
    monkeypatch.setitem(LAYOUT_KIND, (n, k), "rotate")
    mask, _, idx = layout_indices((n, k), 256, stripe, first_page=31)
    g = idx.view(n // 64, k // 256)
    home = (g ^ (g >> 3) ^ (g >> 6) ^ (mask >> (g >> 7))) & 1
    assert (g.diff(dim=1) == 16).all()
    assert (home[:, 0] == (torch.arange(n // 64) * 64 // stripe & 1)).all()
    for i in range(0, n - stripe, 2 * stripe):
        count = min(stripe, n - i - stripe) // 64
        left, right = i // 64, (i + stripe) // 64
        assert (home[left : left + count] != home[right : right + count]).all()


@pytest.mark.parametrize("unit", [512, 1024])
def test_wide_granule(monkeypatch, unit):
    nk = (1792, 5120)
    monkeypatch.setitem(LAYOUT_KIND, nk, "v1")
    _, _, idx = layout_indices(nk, unit, 256)
    tile = idx.view(1792 // 64, 64 * unit // GRAN, 5120 // unit)
    assert (tile.diff(dim=1) == 2).all()
    if unit == 512:
        assert (tile.view(-1, 2).diff(dim=1) == 16).all()
    with pytest.raises(ValueError):
        check_layout(nk, "k4", unit, 256)


@pytest.mark.parametrize("n,k", [(5120, 8192), (5120, 2048)])
def test_compute_panel_phase(n, k):
    unit, stripe = BLOCK_LAYOUTS[n, k]
    cols = torch.arange(0, n, 128)[:, None]
    q0 = extra_q(cols, k, unit, stripe)
    phases = 0x51AD62
    for start in (0, k // 2) if k == 8192 else (0,):
        base = q0 + start // unit * 8
        delta = torch.arange((k - start) // unit) * 8
        q = base + delta
        expected = (cols // stripe) ^ (q >> 2) ^ (q >> 5) ^ (phases >> (q >> 6))
        bits = (phases >> (base >> 6)) ^ -(((base >> 2) ^ (cols // stripe)) & 1)
        half = (bits >> (delta >> 6)) ^ (delta >> 5)
        assert torch.equal(half & 1, expected & 1)


def test_compute_short_k_strided_pair():
    unit, stripe = BLOCK_LAYOUTS[8192, 1280]
    cols = torch.arange(0, 8192, 128)[:, None]
    q = extra_q(cols, 1280, unit, stripe) + 2 * torch.arange(10)
    half = ((cols // stripe) ^ (q >> 2) ^ (q >> 5) ^ (13 >> (q >> 6))) & 1
    offsets = (2 * q + half) * GRAN
    assert (offsets[:, 1::2] - offsets[:, ::2] == 65536).all()


@pytest.mark.parametrize("n,k", [(25600, 6144), (32768, 1280)])
def test_persistent_prefetch(n, k):
    cols = torch.arange(0, n, 256)
    if n == 25600:
        cols = cols.reshape(-1, 4)[:, :2].flatten()
        advance = 512
        pitch = 2 * advance * k
    else:
        cols = cols[: len(cols) // 2]
        advance = n // 2
        pitch = advance * k
    nxt = cols + advance
    assert torch.cat((cols, nxt)).unique().numel() == n // 256
    unit, stripe = BLOCK_LAYOUTS[n, k]
    assert (((cols ^ nxt) & stripe) == 0).all()
    assert (
        (extra_q(nxt, k, unit, stripe) - extra_q(cols, k, unit, stripe)) * 32768
        == pitch
    ).all()


@pytest.mark.parametrize("n,k", sorted(BLOCK_LAYOUTS))
def test_reject_per_m_pack_override(n, k):
    unit, stripe = BLOCK_LAYOUTS[n, k]
    weight = torch.empty(n, k, dtype=torch.uint8, device="meta")
    with pytest.raises(ValueError, match="fixed"):
        place(weight, unit=unit * 2)
    with pytest.raises(ValueError, match="fixed"):
        place(weight, stripe=stripe // 2)


@pytest.mark.parametrize("run", [1, 2, 4])
def test_cluster_runs(run):
    for width in (7, 20, 25, 28, 50, 100, 128):
        for group in (1, 2, 4, 8, 16):
            if 2 * group > width:
                continue
            rows = 3 * run
            for rot in range(8):
                seen = set()
                full = (rows * (width // (2 * group) * 2 * group)) & -8
                for cid in range(width * rows):
                    r, c = coords(
                        cid,
                        rows,
                        width,
                        group,
                        rot,
                        lambda cond, x, y: x if cond else y,
                        run,
                    )
                    assert 0 <= r < rows and 0 <= c < width
                    if cid < full:
                        assert (c // group) & 1 == ((cid + rot) >> 2) & 1
                    seen.add((r, c))
                assert len(seen) == width * rows


@pytest.mark.parametrize("run", [3, 9])
def test_odd_m_tail(run):
    # M=576 with 64-row tiles leaves a half-octet of unpaired N tiles.
    for rotation in range(8):
        seen = {
            coords(cid, 9, 28, 4, rotation, lambda c, a, b: a if c else b, run)
            for cid in range(9 * 28)
        }
        assert seen == {(r, c) for r in range(9) for c in range(28)}


@pytest.mark.parametrize("run", [2, 4, 8])
def test_bmm_xcd_reuse(run):
    for rotation in range(8):
        columns = [set() for _ in range(8)]
        seen = set()
        for cid in range(224):
            row, col = coords(
                cid, 8, 28, 4, rotation, lambda c, a, b: a if c else b, run
            )
            xcd = (cid + rotation) % 8
            columns[xcd].add(col)
            seen.add((row, col))
        assert seen == {(m, n) for m in range(8) for n in range(28)}
        for lane, tiles in enumerate(columns):
            assert tiles == {lane, 8 + lane, 16 + lane, 24 + lane % 4}


def test_phase_window():
    for base in range(0, 84 * 64, 96):
        for phases in (0, (1 << 84) - 1, int("a5" * 11, 16), int("5a" * 11, 16)):
            page = base >> 6
            lo = (phases & ((1 << 64) - 1)) >> (page & 63)
            hi = (phases >> 64) >> (page & 31)
            pair = hi if page >= 64 else lo
            if page == 63:
                pair = (phases >> 63) & 3
            start = (base >> 5) & 1
            mask = (
                ((pair & 1) | ((pair >> start) << 1 & 2) | ((pair & 2) << 1))
                ^ 2
                ^ -start
            )
            for d in range(0, 96, 2):
                q = base + d
                assert ((mask >> (d >> 5)) ^ (d >> 2)) & 1 == (
                    (phases >> (q >> 6)) ^ (q >> 2) ^ (q >> 5)
                ) & 1
