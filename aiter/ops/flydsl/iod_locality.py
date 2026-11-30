# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""IOD-local placement of MoE GEMM weights on gfx1250 (SPX + NPS1).

A 16 KiB granule at ``addr`` is homed on IOD domain
``a14 ^ a17 ^ a20 ^ phase[addr >> 21]``; the per-2 MiB-page phase is
physical, so it is probed once per allocation (``kernels/iod_loc_probe``).
Workgroup b runs on domain ``((b + c) % 8) >= 4``, c the rotation of its
launch, which the kernels read at run time (``launch_rotation``).

``place_w13`` / ``place_w2`` (``aiter.ops.shuffle.moe_shuffle_weight_scale``,
at weight-load time) re-lay a preshuffled weight ([E, N/16, K/2*16] bytes)
and its n32k4 scales ([E, N/32, K] bytes) in their own storage, for one
tile_n x tile_k layout tiling (tile_n * tile_k = 64 Ki). Each storage is
whole 32 KiB granule pairs, 64 KiB aligned, q0 pairs past a page start; a
pair has one granule on each domain, so local granule g of domain d is the
storage's granule 2 g + bit, bit = d ^ phase[q / 64] ^ (k >> 2) ^ (k >> 5)
for q = g + q0, k = q % 64. A tensor whose storage does not start on a
64 KiB boundary (the caching allocator only aligns segment starts; a tensor
carved from a reused block is 512 B aligned) is first moved to a 64 KiB
aligned copy, which the caller's tensor is rebound to (``_aligned_copy``).
The n-tiles of an expert run in domain groups of ``group`` (a power of two
dividing the even NT): unit (expert e, n-tile nt) of group i = nt / group is
on domain i % 2 with local index
lu = e * NT/2 + (i / 2) * group + nt % group, so a cluster of consecutive
n-tiles inside one group reads one domain. An odd last group splits: its
first half on domain 0, the rest on domain 1, local index
e * NT/2 + (NT / group / 2) * group + nt % (group / 2). In the weight, its local granules lu * 2 KT + j,
j = 4 (m / 2) + 2 h + m % 2, hold B rows [tile_n/32 h, ... + tile_n/32)
x tile_k*8 B of k-tile m (half h, one wave's share). In the scale, its
2 KiB B-scale stages of k-tiles m sit at byte (lu * KT + m) * 2 KiB of the
domain's local granules, back to back. A small table, which the kernels take
as ``arg_loc_phase``, holds two 64-bit masks per unit id e * NT + nt: bit j
of the first is ``bit`` of the unit's B pair lu * 2 KT + j, of the second
``bit`` of its scale pair lu * KT * 2 KiB / 16 KiB + j. A tile's B and scale
addresses then follow from one table read and no page phases.
The k-tile pairs 2i, 2i + 1 of a half sit 32 KiB apart (q0 even keeps
them in pairs 2c, 2c + 1, which share a17 and a20), so a GEMM tiled
tile_n/2 x 2 tile_k reads the same layout (``b_placed=2``) with one TDM load
per wave and k-tile. Those two tilings are the only readers of a placed
weight: ``lookup`` raises for any other.
"""

import logging
import os

import numpy as np
import torch

logger = logging.getLogger("aiter")

GRAN = 16384
PAGE = 2 << 20
LOCAL_PER_PAGE = PAGE // GRAN // 2
SC_STAGE = 2048

# Placed weight address -> (phase table, weight, scale, N, K, layout tile).
# Holding the tensors keeps their addresses, the key, from being reused.
_PLACED = {}


def supported(N, K, tile_n, tile_k, group=1) -> bool:
    """Whether a placed layout exists for this layout tiling and domain group."""
    kt = K // tile_k
    return (
        tile_n * tile_k == 4 * GRAN
        and tile_n % 128 == 0
        and N % (2 * tile_n) == 0
        and N % (group * tile_n) == 0
        and (group % 2 == 0 or (N // tile_n // group) % 2 == 0)
        and K % (2 * tile_k) == 0
        and 2 * kt <= LOCAL_PER_PAGE
    )


def placed_ratio(layout, tile_n, tile_k):
    """``b_placed`` for a GEMM tiled tile_n x tile_k on ``layout``, or 0."""
    for r in (1, 2):
        if (tile_n * r, tile_k) == (layout[0], layout[1] * r):
            return r
    return 0


def _span(t: torch.Tensor):
    """Bytes (lo, hi) of the device allocation holding ``t``: the probe may
    read them. ``t``'s own bytes when the runtime does not say."""
    import ctypes

    nbytes = t.numel() * t.element_size()
    own = (t.data_ptr(), t.data_ptr() + nbytes)
    try:
        hip = ctypes.CDLL("libamdhip64.so")
        base, size = ctypes.c_void_p(), ctypes.c_size_t()
        err = hip.hipMemGetAddressRange(
            ctypes.byref(base), ctypes.byref(size), ctypes.c_void_p(t.data_ptr())
        )
    except (OSError, AttributeError):
        return own
    if err or not base.value or base.value + size.value < own[1]:
        return own
    return base.value, base.value + size.value


def _storage_unfit(t: torch.Tensor):
    """Why ``t``'s bytes cannot be placed in place, or None."""
    from .kernels.iod_loc_probe import probe_windows

    nbytes = t.numel() * t.element_size()
    if t.data_ptr() % (4 * GRAN):
        return f"starts {t.data_ptr() % (4 * GRAN)} B past a 64 KiB boundary"
    if nbytes % (2 * GRAN):
        return f"{nbytes} B is not whole 32 KiB granule pairs"
    if probe_windows(t.data_ptr(), nbytes, *_span(t)) is None:
        return "a page it touches has no 256 KiB of its allocation to probe"
    return None


def _aligned_copy(t: torch.Tensor) -> torch.Tensor:
    """A copy of contiguous ``t`` (shape, dtype, device and bytes) whose
    storage starts on a 64 KiB boundary: at most 64 KiB more than ``t``."""
    nbytes = t.numel() * t.element_size()
    raw = torch.empty(nbytes + 4 * GRAN, dtype=torch.uint8, device=t.device)
    off = (-raw.data_ptr()) % (4 * GRAN)
    out = raw[off : off + nbytes]
    out.copy_(t.detach().reshape(-1).view(torch.uint8))
    return out.view(t.dtype).view(t.shape)


def _probe(t: torch.Tensor, npass: int = 4):
    from .kernels.iod_loc_probe import probe_phase

    torch.cuda.synchronize()
    return probe_phase(t.view(torch.uint8).view(-1), npass, _span(t))


def _scatter(dst: torch.Tensor, units: torch.Tensor, phase, q0) -> None:
    """Write ``units`` [2, n, 16 KiB] (domain, local granule) into ``dst``'s
    granules; ``q0`` granule pairs precede ``dst`` in its first page."""
    n = units.shape[1]
    g = np.arange(n)
    q = g + q0
    pg, k = q // LOCAL_PER_PAGE, q % LOCAL_PER_PAGE
    dg = dst.view(-1, GRAN)
    for d in range(2):
        bit = (d ^ phase[pg] ^ (k >> 2) ^ (k >> 5)) & 1
        ids = torch.from_numpy((g << 1) | bit)
        dg[ids.to(dst.device)] = units[d]


def _units(E, nt, group):
    """Domain and local index of every unit id e nt + n-tile."""
    u = np.arange(E * nt)
    e, n = u // nt, u % nt
    gi, r = n // group, n % group
    d = gi & 1
    lu = gi // 2 * group + r
    ng = nt // group
    if ng % 2:
        last = gi == ng - 1
        d = np.where(last, r // (group // 2), d)
        lu = np.where(last, ng // 2 * group + r % (group // 2), lu)
    return d, lu + e * (nt // 2)


def _domain_order(E, nt, group):
    """[2, E nt / 2] unit ids (e nt + n-tile) of each domain, by local index."""
    d, lu = _units(E, nt, group)
    order = np.empty((2, E * nt // 2), dtype=np.int64)
    order[d, lu] = np.arange(E * nt)
    return torch.from_numpy(order)


def _masks(d, g0, phase, q0):
    """[n] uint64: bit j picks which granule of pair g0 + j is domain d's
    (``_scatter``'s bit), for each unit's d and first pair g0."""
    q = g0[:, None] + q0 + np.arange(64)
    k = q % LOCAL_PER_PAGE
    ph = phase[np.minimum(q // LOCAL_PER_PAGE, phase.size - 1)]
    bit = ((d[:, None] ^ ph ^ (k >> 2) ^ (k >> 5)) & 1).astype(np.uint64)
    return (bit << np.arange(64, dtype=np.uint64)).sum(1, dtype=np.uint64)


def _gather(units, order):
    """[2, n, 16 KiB]: ``units`` [unit, ...] picked per domain by ``order``."""
    out = units.new_empty((2, order.shape[1]) + tuple(units.shape[1:]))
    for d in range(2):
        torch.index_select(units, 0, order[d], out=out[d])
    return out.view(2, -1, GRAN)


def _place(w, w_scales, E, N, K, tile_n, tile_k, group):
    """Re-lay ``w`` / ``w_scales`` (contiguous uint8) in place; their phase table, or None."""
    nt, kt = N // tile_n, K // tile_k
    bstage = tile_n * tile_k // 2
    probes = []
    for t in (w, w_scales):
        phase, weak, agree, rotations = _probe(t)
        if phase is None:
            logger.warning(
                "[iod_locality] workgroup classes off the IOD domain formula "
                "(agreement %s, launch rotations %s); weight %s stays unplaced",
                np.round(agree, 2).tolist(),
                rotations,
                tuple(w.shape),
            )
            return None
        probes.append((phase, weak, agree, rotations))

    # [unit, half h, rows, KT/2, q, row] -> [unit, KT/2, h, q, 16 KiB]: local
    # granule j = 4 i + 2 h + q of the unit; then each domain's units in local
    # order. The gathers copy, so w can take the bytes back.
    rows = tile_n // 32
    qb, qs = ((t.data_ptr() % PAGE) // (2 * GRAN) for t in (w, w_scales))
    order = _domain_order(E, nt, group).to(w.device)
    b = w.reshape(E * nt, 2, rows, kt // 2, 2, bstage // (2 * rows))
    b = _gather(b.permute(0, 3, 1, 4, 2, 5), order)
    _scatter(w, b, probes[0][0], qb)
    del b
    # [unit, rows, KT, row] -> [unit, KT, 2 KiB stage].
    s = _gather(w_scales.reshape(E * nt, rows, kt, -1).permute(0, 2, 1, 3), order)
    _scatter(w_scales, s, probes[1][0], qs)
    del s
    d, lu = _units(E, nt, group)
    table = np.stack(
        [
            _masks(d, lu * 2 * kt, probes[0][0], qb),
            _masks(d, lu * kt * SC_STAGE // GRAN, probes[1][0], qs),
        ],
        1,
    ).view(np.int32)
    torch.cuda.synchronize()
    logger.info(
        "[iod_locality] placed weight %s in place for %dx%d tiles: %d + %d pages, "
        "weak %d + %d, class agreement >= %.3f, launch rotations %s",
        tuple(w.shape),
        tile_n,
        tile_k,
        probes[0][0].size,
        probes[1][0].size,
        probes[0][1],
        probes[1][1],
        min(p[2].min() for p in probes),
        probes[0][3],
    )
    return torch.from_numpy(np.ascontiguousarray(table)).to(w.device)


# The layout tiling of each placed weight: every 16 KiB granule is one wave's
# B half of a k-tile. It serves that tiling and the one with tile_n halved and
# tile_k doubled (``placed_ratio``): GEMM1 runs 256 x 256 at every tuned token
# count, GEMM2 512 x 128 or 256 x 256. A domain group (two layout n-tiles)
# holds a cluster_n 2 GEMM1 cluster and a cluster_n 4 GEMM2 one at 256 x 256.
W13_TILE, W13_GROUP = (256, 256), 2
W2_TILE, W2_GROUP = (512, 128), 2


def mode() -> int:
    """1 on gfx1250 (place the MoE weights at load time and run the
    domain-parity persistent schedule on the IOD-local B), 0 elsewhere."""
    from aiter.jit.utils.chip_info import get_gfx

    return 1 if get_gfx() == "gfx1250" else 0


def _register(weight, scale, experts_cnt, tile, group):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("IOD placement must run before CUDA graph capture")
    E = int(experts_cnt or weight.shape[0])
    N = int(weight.shape[-2])
    K = int(weight.shape[-1]) * 2
    if weight.data_ptr() in _PLACED:
        return True
    why = None
    # The storages placed: the tensors' own, or a 64 KiB-aligned copy of one
    # that is not (the bytes must still be whole granule pairs).
    use = [weight.detach(), scale.detach()]
    if not supported(N, K, *tile, group):
        why = f"no placed layout for {tile[0]}x{tile[1]} tiles in groups of {group}"
    elif not (weight.is_contiguous() and scale.is_contiguous()):
        why = "weight or scale is not contiguous"
    else:
        for i, name in enumerate(("weight", "scale")):
            unfit = _storage_unfit(use[i])
            if unfit and (use[i].numel() * use[i].element_size()) % (2 * GRAN) == 0:
                copy = _aligned_copy(use[i])
                if _storage_unfit(copy) is None:
                    use[i], unfit = copy, None
            if unfit:
                why = f"its {name} {unfit}"
                break
    if why:
        logger.warning(
            "[iod_locality] weight %s stays unplaced: %s", tuple(weight.shape), why
        )
        return False
    table = _place(
        use[0].view(torch.uint8),
        use[1].view(torch.uint8),
        E,
        N,
        K,
        *tile,
        group,
    )
    if table is None:
        return False
    for t, u in ((weight, use[0]), (scale, use[1])):
        if u.data_ptr() != t.data_ptr():
            logger.info(
                "[iod_locality] weight %s: its %s moved to a 64 KiB-aligned copy "
                "(%d B)",
                tuple(weight.shape),
                "weight" if t is weight else "scale",
                u.numel() * u.element_size(),
            )
            t.data = u
    _PLACED[weight.data_ptr()] = (table, use[0], use[1], N, K, tile, group)
    return True


def place_w13(w13: torch.Tensor, w13_scale: torch.Tensor, experts_cnt=None) -> bool:
    """Re-lay a shuffled GEMM1 weight and its scale IOD-placed, in place.

    ``w13`` / ``w13_scale`` are shuffled by ``moe_shuffle_weight_scale``
    (GUGU, gate_up), which calls this. On success both keep their shape and
    dtype but hold the placed layout, which only the grouped GEMM / S1F
    tilings that ``lookup`` serves can read; one whose storage does not start
    on a 64 KiB boundary is rebound (``.data``) to a 64 KiB-aligned copy, its
    old storage released, so the caller must not hold other views of it.
    Call once per layer at weight-load time, outside CUDA graph capture.
    Returns False, leaving both untouched, when the shape has no placed
    layout, a storage is not whole granule pairs, or the probe finds pages
    whose IOD home does not follow the address formula.
    """
    return _register(w13, w13_scale, experts_cnt, W13_TILE, W13_GROUP)


def place_w2(w2: torch.Tensor, w2_scale: torch.Tensor, experts_cnt=None) -> bool:
    """``place_w13`` for the shuffled GEMM2 weight, laid out for 512 x 128 tiles
    (served to 256 x 256 as well)."""
    return _register(w2, w2_scale, experts_cnt, W2_TILE, W2_GROUP)


def placed_tile(w):
    """Layout (tile_n, tile_k) of ``w`` if it was placed, else None."""
    if not _PLACED:
        return None
    hit = _PLACED.get(w.data_ptr())
    return None if hit is None else hit[5]


def pin_tile(w, tile_n=None):
    """(tile_n, tile_k) a GEMM reading a placed ``w`` runs: the halved layout
    tiling when the tuned tile_n already matches it, else the layout tiling.
    None if ``w`` is not placed."""
    layout = placed_tile(w)
    if layout is None:
        return None
    ln, lk = layout
    return (ln // 2, lk * 2) if tile_n == ln // 2 else (ln, lk)


def lookup(w, w_scales, N, K, tile_n, tile_k):
    """(phase table, ``b_placed``, domain group) of ``w`` for a tile_n x tile_k
    GEMM, or (None, 0, 0) when ``w`` was not placed. Raises when ``w`` was
    placed but this GEMM cannot read it."""
    if not _PLACED:
        return None, 0, 0
    hit = _PLACED.get(w.data_ptr())
    if hit is None:
        return None, 0, 0
    table, _, scale, pn, pk, layout, group = hit
    r = placed_ratio(layout, tile_n, tile_k)
    if scale.data_ptr() != w_scales.data_ptr() or (pn, pk) != (N, K) or not r:
        raise ValueError(
            f"[iod_locality] weight {tuple(w.shape)} is IOD-placed for N={pn} "
            f"K={pk} {layout[0]}x{layout[1]} tiles; a N={N} K={K} "
            f"{tile_n}x{tile_k} GEMM (or a different scale tensor) cannot read it"
        )
    return table, r, group
