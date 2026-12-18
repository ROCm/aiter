# SPDX-License-Identifier: MIT
"""Single-copy MX32 B placement for DSv4 on gfx1250 SPX + NPS1.

Call ``b = place(shuffled)`` once and keep the returned allocation live.
Pass ``b`` and ``kernel_for(m, n, k, main_kernel_name)`` to
``run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250``. Scales are unchanged.
The probe and pack synchronize and must run outside graph capture.

For 1x32 scales each 2048-column slab splits into two 1024-column domains. Inside
one domain a pair of 256-column tiles advances through K together. Thus
four consecutive 256-K panels of a 32/64-column decode tile have a
constant 256 KiB pitch and one phase, and compute can read four adjacent
64-column granules in one strided TDM. For 32x32 scales BLOCK_LAYOUTS fixes
both packing dimensions per (N,K); changing M only changes launch metadata.
"""

from dataclasses import dataclass, replace

import torch

GRAN = 16384
PAGE = 2 << 20
PITCH = 256 << 10
SHAPES = {(7168, 16384), (8192, 1536), (65536, 1536)}
# (N, K) -> (K elements per panel, N columns per IOD stripe).
BLOCK_LAYOUTS = {
    (5120, 8192): (256, 512),
    (1792, 5120): (256, 256),
    (25600, 6144): (128, 2048),
    (32768, 1280): (128, 4096),
}


@dataclass(frozen=True)
class PlacedWeight:
    storage: torch.Tensor
    shape: tuple
    phases: int
    unit: int = 0
    high: int = 0
    fast: int = 0
    stripe: int = 0
    order: int = 0


# BF16 output, B=1. Store only launch parameters; B is packed once per (N,K).
_BLOCK_PROFILES = {
    (1, 5120, 8192): ("t16x32x1024_mw1_nw2_nb4_sk1_cm1_cn1", 1),
    (2, 5120, 8192): ("t16x32x1024_mw1_nw2_nb4_sk1_cm1_cn1", 1),
    (4, 5120, 8192): ("t16x32x1024_mw1_nw2_nb4_sk1_cm1_cn1", 1),
    (8, 5120, 8192): ("t16x32x1024_mw1_nw2_nb4_sk1_cm1_cn1", 1),
    (16, 5120, 8192): ("t16x32x1024_mw1_nw2_nb4_sk1_cm1_cn1", 1),
    (32, 5120, 8192): ("t16x64x1024_mw1_nw4_nb3_sk1_cm1_cn1", 1),
    (64, 5120, 8192): ("t32x64x1024_mw2_nw2_nb3_sk1_cm1_cn1", 1),
    (128, 5120, 8192): ("t64x64x512_mw2_nw2_nb3_sk1_cm1_cn1", 1),
    (256, 5120, 8192): ("t64x128x512_mw1_nw4_nb3_sk1_cm1_cn1", 2),
    (1, 1792, 5120): ("t16x32x1024_mw1_nw2_nb4_sk1_cm1_cn1", 1),
    (2, 1792, 5120): ("t16x32x1024_mw1_nw2_nb4_sk1_cm1_cn1", 1),
    (4, 1792, 5120): ("t16x32x1024_mw1_nw2_nb4_sk1_cm1_cn1", 1),
    (8, 1792, 5120): ("t16x32x1024_mw1_nw2_nb4_sk1_cm1_cn1", 1),
    (16, 1792, 5120): ("t16x32x1024_mw1_nw2_nb4_sk1_cm1_cn1", 1),
    (32, 1792, 5120): ("t16x32x1024_mw1_nw2_nb4_sk1_cm1_cn1", 1),
    (64, 1792, 5120): ("t32x64x1024_mw2_nw2_nb3_sk1_cm1_cn1", 1),
    (128, 1792, 5120): ("t32x64x1024_mw2_nw2_nb3_sk1_cm1_cn1", 4),
    (256, 1792, 5120): ("t32x64x512_mw2_nw2_nb4_sk1_cm1_cn1", 2),
    (512, 25600, 6144): ("t256x256x128_mw2_nw2_nb4_sk1_cm1_cn2", 1),
    (768, 25600, 6144): ("t256x256x128_mw2_nw2_nb4_sk1_cm3_cn2", 1),
    (960, 25600, 6144): ("t256x256x128_mw2_nw2_nb4_sk1_cm2_cn4", 2),
    (1024, 25600, 6144): ("t256x256x128_mw2_nw2_nb4_sk1_cm4_cn4", 1),
    (1536, 25600, 6144): ("t256x256x128_mw2_nw2_nb4_sk1_cm2_cn4", 3),
    (1920, 25600, 6144): ("t256x256x128_mw2_nw2_nb4_sk1_cm4_cn4", 2),
    (2048, 25600, 6144): ("t256x256x128_mw2_nw2_nb4_sk1_cm4_cn4", 2),
    (3072, 25600, 6144): ("t256x256x128_mw2_nw2_nb4_sk1_cm4_cn4", 3),
    (3840, 25600, 6144): ("t256x256x128_mw2_nw2_nb2_sk1_cm1_cn4", 15),
    (4096, 25600, 6144): ("t256x256x128_mw2_nw2_nb4_sk1_cm4_cn4", 4),
    (6144, 25600, 6144): ("t256x256x128_mw2_nw2_nb4_sk1_cm4_cn4", 6),
    (7680, 25600, 6144): ("t256x256x128_mw2_nw2_nb4_sk1_cm2_cn4", 15),
    (8192, 25600, 6144): ("t256x256x128_mw2_nw2_nb4_sk1_cm4_cn4", 1),
    (512, 32768, 1280): ("t256x256x128_mw2_nw2_nb4_sk1_cm2_cn4", 1),
    (768, 32768, 1280): ("t256x256x128_mw2_nw2_nb2_sk1_cm3_cn4_ps2", 1),
    (960, 32768, 1280): ("t256x256x128_mw2_nw2_nb2_sk1_cm4_cn4_ps2", 1),
    (1024, 32768, 1280): ("t256x256x128_mw2_nw2_nb2_sk1_cm4_cn4_ps2", 1),
    (1536, 32768, 1280): ("t256x256x128_mw2_nw2_nb2_sk1_cm3_cn4_ps4", 2),
    (1920, 32768, 1280): ("t256x256x128_mw2_nw2_nb2_sk1_cm4_cn2_ps2", 1),
    (2048, 32768, 1280): ("t256x256x128_mw2_nw2_nb2_sk1_cm4_cn4_ps4", 1),
    (3072, 32768, 1280): ("t256x256x128_mw2_nw2_nb2_sk1_cm4_cn2_ps2", 3),
    (3840, 32768, 1280): ("t256x256x128_mw2_nw2_nb2_sk1_cm3_cn1_ps2", 5),
    (4096, 32768, 1280): ("t256x256x128_mw2_nw2_nb2_sk1_cm4_cn4_ps4", 4),
    (6144, 32768, 1280): ("t256x256x128_mw2_nw2_nb2_sk1_cm4_cn2_ps4", 1),
    (7680, 32768, 1280): ("t256x256x128_mw2_nw2_nb2_sk1_cm2_cn2_ps4", 1),
    (8192, 32768, 1280): ("t256x256x128_mw2_nw2_nb2_sk1_cm4_cn4_ps4", 4),
}


def block_profile(m, weight):
    """Select a 32x32-scale kernel without changing the packed allocation."""
    n, k = weight.shape
    profile = _BLOCK_PROFILES.get((m, n, k))
    if profile is None:
        raise ValueError(f"no IOD block profile for {(m, n, k)}; specify kernel_name")
    suffix, order = profile
    prefix = (
        "flydsl_bmm_mxfp8_32_wmma_"
        if weight.unit == 256
        else "flydsl_mxfp8_32_bpreshuffle_compute_wmma_"
    )
    return prefix + suffix, replace(weight, order=order, fast=3 if k == 1280 else 1)


def pair_index(col, k):
    """32 KiB pair containing the first K panel; col counts FP8 rows of B."""
    local = (col // 2048) * 1024 + col % 1024
    return (local // 512) * (k // 256) * 8 + (local % 512) // 64


def slots(n, k, phases):
    """Indices of 16 KiB granules in logical (N/64, K/256) order."""
    col = torch.arange(n // 64)[:, None] * 64
    q = pair_index(col, k) + torch.arange(k // 256) * 8
    phase = torch.as_tensor(phases, dtype=torch.int64)[q >> 6]
    half = ((col >> 10) ^ (q >> 2) ^ (q >> 5) ^ phase) & 1
    return 2 * q + half


def extra_q(col, k, unit, stripe):
    # 1x32 decode passes zero for the optional block layout.
    stripe = stripe or 1024
    local = col // (2 * stripe) * stripe + col % stripe
    group = 512 if unit == 256 else 256
    return local // group * (group * k // GRAN) + local % group // (GRAN // unit)


def place(shuffled, unit=None, *, stripe=0, page_offset=0):
    """Pack once before graph capture, after the standard (16,16) shuffle."""
    from .kernels.iod.probe import probe_pages

    shape = tuple(shuffled.shape)
    legacy = shape in SHAPES
    layout = (256, 0) if legacy else BLOCK_LAYOUTS.get(shape)
    if layout is None or unit not in (None, layout[0]) or stripe not in (0, layout[1]):
        raise ValueError(f"expected fixed (unit, stripe)={layout} for IOD B {shape}")
    unit, stripe = layout
    if (
        not shuffled.is_cuda
        or not shuffled.is_contiguous()
        or shuffled.element_size() != 1
    ):
        raise ValueError("expected a contiguous DSv4 FP8 matrix on gfx1250")
    n, k = shuffled.shape
    slab = 2048 if legacy else max(1024, 2 * stripe)
    size = (((n + slab - 1) // slab) * slab * k + PAGE - 1) // PAGE * PAGE
    device = shuffled.device
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("pack B before graph capture")
        if not torch.cuda.get_device_properties(device).gcnArchName.startswith(
            "gfx1250"
        ):
            raise ValueError("requires gfx1250")
        # HIP 7.16 contiguous allocations are uncached. Measure the phase
        # of every page of this ordinary, cacheable allocation instead.
        if not 0 <= page_offset <= 16:
            raise ValueError("page_offset must be between 0 and 16")
        buf = torch.empty(
            size + PAGE * (1 + page_offset), dtype=torch.uint8, device=device
        )
        off = -buf.data_ptr() % PAGE + page_offset * PAGE
        storage = buf[off : off + size]
        storage.zero_()
        phases = probe_pages(storage.data_ptr(), range(size // PAGE), device)
        if phases is None:
            # A cold launch can miss the queue-rotation agreement threshold.
            # Repeat the full vote on the same pages, never guess a phase.
            phases = probe_pages(storage.data_ptr(), range(size // PAGE), device)
        if phases is None:
            raise RuntimeError("unstable IOD phase probe; cannot place B")
        mask = sum(int(bit) << i for i, bit in enumerate(phases))
        high = mask >> 64
        mask = (mask + (1 << 63)) % (1 << 64) - (1 << 63)
        width = GRAN // unit
        if legacy:
            idx = slots(n, k, phases).flatten().to(device)
        else:
            col = torch.arange(n // width)[:, None] * width
            q = extra_q(col, k, unit, stripe) + torch.arange(k // unit) * (
                8 if unit == 256 else 2
            )
            half = (
                (col // stripe) ^ (q >> 2) ^ (q >> 5) ^ torch.as_tensor(phases)[q >> 6]
            ) & 1
            idx = (2 * q + half).flatten().to(device)
            assert idx.unique().numel() == idx.numel()
        panels = shuffled.view(torch.uint8).view(
            n // width, width // 16, k // unit, unit * 16
        )
        storage.view(-1, GRAN)[idx] = panels.transpose(1, 2).reshape(-1, GRAN)
        return PlacedWeight(
            storage, (n, k), mask, 0 if legacy else unit, high, stripe=stripe
        )


def kernel_for(m, n, k, baseline):
    """Only select tiles that can consume this one physical layout."""
    prefix = "flydsl_mxfp8_32_bpreshuffle_"
    if (n, k) not in SHAPES or m not in (
        16,
        32,
        64,
        128,
        256,
        512,
        1024,
        2048,
        4096,
        8192,
        16384,
        32768,
    ):
        raise ValueError("no DSv4 IOD profile for this shape")
    if n == 8192 and m == 32768:
        return prefix + "compute_wmma_t256x256x128_mw2_nw2_nb2_sk1_cm4_cn2_ps8_mr4_cv"
    if n == 8192 and m <= 32:
        # All three 512-K panels fit in LDS; no steady-state refill.
        mw = m // 16
        return prefix + f"wmma_t{m}x64x512_mw{mw}_nw{4//mw}_nb3_sk1_cm1_cn1"
    if n == 7168 and m == 1024:
        return prefix + "compute_wmma_t128x256x128_mw2_nw2_nb3_sk1_cm2_cn2"
    if n == 7168 and m == 128:
        return prefix + "compute_wmma_t128x128x128_mw2_nw2_nb4_sk2_cm1_cn4_fsk"
    if n == 7168 and m == 256:
        return prefix + "compute_wmma_t128x256x128_mw2_nw2_nb3_sk4_cm2_cn1_fsk"
    if n == 7168 and m >= 8192:
        return baseline.replace("_cm4", "_cm2") + "_mr8"
    if n == 65536 and m == 512:
        return baseline + "_ps2_cv"
    if n == 65536 and m == 1024:
        return baseline + "_ps4_cv"
    if n == 65536 and m == 16384:
        return baseline + "_rn"
    if n == 65536 and m == 64:
        return prefix + "wmma_t64x256x256_mw1_nw4_nb3_sk1_cm1_cn1"
    if n == 65536 and m == 128:
        return prefix + "compute_wmma_t128x256x128_mw2_nw2_nb3_sk1_cm1_cn4"
    return baseline


def coords(cid, count, width, group, rotation, select, run=1):
    """Permute complete octets of clusters, keeping the unpaired slab intact."""
    paired = width // (2 * group) * (2 * group)
    end = count * paired
    # Group the last (odd) slab after all full slabs in the flattened grid.
    phase = (cid + rotation) & 7
    if width == 28 and group == 4 and run > 1:
        # Keep one B column per stripe on each XCD across all M rows.
        # In the unpaired stripe the two domains share a column, not a row.
        octet = cid >> 3
        block = octet // run
        row = select(
            cid < end,
            (block // 3) * run + octet % run,
            (octet - count * 3) * 2 + (phase >> 2),
        )
        col = select(cid < end, (block % 3) * 8 + phase, 24 + (phase & 3))
        return row, col
    rank = (cid & -8) + ((phase & 3) << 1) + (phase >> 2)
    if paired % 8:
        rank = select(cid < (end & -8), rank, cid)
    if run > 1:
        # Visit `run` M clusters before moving on to the next pair of B tiles.
        row = rank // (paired * run) * run + ((rank >> 1) % run)
        col = rank // (run * 2) % (paired // 2) * 2 + (rank & 1)
    else:
        row = rank // paired
        col = rank % paired
    col = col // (2 * group) * (2 * group) + ((col >> 1) % group) + (col & 1) * group
    if width != paired:
        tail = width - paired
        row = select(cid < end, row, (cid - end) // tail)
        col = select(cid < end, col, paired + (cid - end) % tail)
    return row, col


def tail_first_col(cid, rotation, select):
    """Launch the unpaired columns first, then six domain-aligned octets."""
    col = select(cid < 2, 48 + cid, ((cid - 2) & -8) + ((cid + rotation) & 7))
    # Swap adjacent columns in the second domain to stagger the two B reads.
    return col ^ ((col >> 2) & 1)


def remap(
    x,
    y,
    z,
    cm,
    cn,
    ck,
    tn,
    ny,
    xcd=0,
    m_first=False,
    stripe=1024,
    rows=0,
    run=1,
    tail_first=False,
):
    import flydsl.expr as fx

    from .kernels.iod.device import launch_rotation

    nx = fx.Int32(fx.grid_dim.x) // cm
    nz = fx.Int32(fx.grid_dim.z) // ck
    cid = (fx.Int32(z) // ck * ny + fx.Int32(y) // cn) * nx + fx.Int32(x) // cm
    rot = launch_rotation()
    if tail_first:
        assert rows == 1 and ny == 50 and stripe == 4 * tn * cn
        col = tail_first_col(fx.Int32(y) // cn, rot, lambda c, a, b: c.select(a, b))
        return x, col * cn + fx.Int32(y) % cn, z
    if rows:
        row, col = coords(
            cid, rows, ny, stripe // (tn * cn), rot, lambda c, a, b: c.select(a, b), run
        )
        # Flatten the grid's M chunks; split-K and batch are both one.
        return row * cm + fx.Int32(x) % cm, col * cn + fx.Int32(y) % cn, fx.Int32(0)
    if m_first and ny % (2 * (1024 // tn)) == 0:
        phase = (cid + rot) & 7
        rank = (cid & -8) + ((phase & 3) << 1) + (phase >> 2)
        rank = (cid < ((nx * ny) & -8)).select(rank, cid)
        group = 1024 // tn
        pair = (rank >> 1) // nx
        col = (pair // group) * (2 * group) + (rank & 1) * group + pair % group
        return (rank >> 1) % nx, col, z
    row, col = coords(
        cid, nx * nz, ny, stripe // (tn * cn), rot, lambda c, a, b: c.select(a, b)
    )
    if xcd and ny == 2:
        # Keep consecutive M rows on each XCD within its assigned domain.
        rows = nx * nz
        lane = (cid + rot) & 3
        mapped = lane * (rows >> 2) + (cid >> 3)
        row = ((rows & 3) == 0).select(mapped, row)
    return (
        (row % nx) * cm + fx.Int32(x) % cm,
        col * cn + fx.Int32(y) % cn,
        (row // nx) * ck + fx.Int32(z) % ck,
    )


def half_offset(q, domain, phases):
    import flydsl.expr as fx

    phase = fx.Int32(phases >> fx.Int64(q >> 6))
    return ((phase ^ domain ^ (q >> 2) ^ (q >> 5)) & 1) << 14
