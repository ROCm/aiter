# SPDX-License-Identifier: MIT
"""Single-copy MX32 B placement for DSv4 on gfx1250 SPX + NPS1.

Call ``b = place(shuffled)`` once and keep the returned allocation live.
Pass ``b`` and ``kernel_for(m, n, k, main_kernel_name)`` to
``run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250``. Scales are unchanged.
The probe and pack synchronize and must run outside graph capture.

Each 2048-column slab splits into two 1024-column IOD domains. Inside
one domain a pair of 256-column tiles advances through K together. Thus
four consecutive 256-K panels of a 32/64-column decode tile have a
constant 256 KiB pitch and one phase, and compute can read four adjacent
64-column granules in one strided TDM. Neither layout depends on M.
"""

from dataclasses import dataclass

import torch

GRAN = 16384
PAGE = 2 << 20
PITCH = 256 << 10
SHAPES = {(7168, 16384), (8192, 1536), (65536, 1536)}


@dataclass(frozen=True)
class PlacedWeight:
    storage: torch.Tensor
    shape: tuple
    phases: int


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


def place(shuffled):
    """Pack once before graph capture, after the standard (16,16) shuffle."""
    from .kernels.iod.probe import probe_pages

    if (
        tuple(shuffled.shape) not in SHAPES
        or not shuffled.is_cuda
        or not shuffled.is_contiguous()
        or shuffled.element_size() != 1
    ):
        raise ValueError("expected a contiguous DSv4 FP8 matrix on gfx1250")
    n, k = shuffled.shape
    size = ((n + 2047) // 2048) * 2048 * k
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
        buf = torch.empty(size + PAGE, dtype=torch.uint8, device=device)
        off = -buf.data_ptr() % PAGE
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
        mask -= (mask >> 63) << 64
        idx = slots(n, k, phases).flatten().to(device)
        panels = shuffled.view(torch.uint8).view(n // 64, 4, k // 256, 4096)
        storage.view(-1, GRAN)[idx] = panels.transpose(1, 2).reshape(-1, GRAN)
        return PlacedWeight(storage, (n, k), mask)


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


def coords(cid, count, width, group, rotation, select):
    """Permute complete octets of clusters, keeping the unpaired slab intact."""
    paired = width // (2 * group) * (2 * group)
    end = count * paired
    # Group the last (odd) slab after all full slabs in the flattened grid.
    phase = (cid + rotation) & 7
    rank = (cid & -8) + ((phase & 3) << 1) + (phase >> 2)
    if paired % 8:
        rank = select(cid < (end & -8), rank, cid)
    row = rank // paired
    col = rank % paired
    col = col // (2 * group) * (2 * group) + ((col >> 1) % group) + (col & 1) * group
    if width != paired:
        row = select(cid < end, row, (cid - end) // group)
        col = select(cid < end, col, paired + (cid - end) % group)
    return row, col


def remap(x, y, z, cm, cn, ck, tn, ny, xcd=0):
    import flydsl.expr as fx

    from .kernels.iod.device import launch_rotation

    nx = fx.Int32(fx.grid_dim.x) // cm
    nz = fx.Int32(fx.grid_dim.z) // ck
    cid = (fx.Int32(z) // ck * ny + fx.Int32(y) // cn) * nx + fx.Int32(x) // cm
    rot = launch_rotation()
    row, col = coords(
        cid, nx * nz, ny, 1024 // (tn * cn), rot, lambda c, a, b: c.select(a, b)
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
