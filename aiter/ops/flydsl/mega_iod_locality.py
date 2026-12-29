# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""IOD-local placement of MoE GEMM weights on gfx1250 (SPX + NPS1).

A 16 KiB granule at ``addr`` is homed on IOD domain
``a14 ^ a17 ^ a20 ^ phase[addr >> 21]``; the per-2 MiB-page phase is
physical, so it is probed once per allocation (``kernels/iod/probe``).
Workgroup b runs on domain ``((b + c) % 8) >= 4``, c the rotation of its
launch, which the kernels read at run time (``launch_rotation``).

``place_w13`` / ``place_w2`` (``aiter.ops.shuffle.moe_shuffle_weight_iod``,
at weight-load time) re-lay a preshuffled weight ([E, N/16, K/2*16] bytes)
and its n32k4 scales ([E, N/32, K] bytes) in their own storage, for one
tile_n x tile_k layout tiling (tile_n * tile_k = 64 Ki). Each storage is
whole 32 KiB granule pairs, 64 KiB aligned, q0 pairs past a page start; a
pair has one granule on each domain, so local granule g of domain d is the
storage's granule 2 g + bit, bit = d ^ phase[q / 64] ^ (k >> 2) ^ (k >> 5)
for q = g + q0, k = q % 64.
The n-tiles of an expert run in domain groups of ``group`` (a power of two
dividing the even NT): unit (expert e, n-tile nt) of group i = nt / group is
on domain i % 2 with local index
lu = e * NT/2 + (i / 2) * group + nt % group, so a cluster of consecutive
n-tiles inside one group reads one domain. An odd last group splits: its
first half on domain 0, the rest on domain 1, local index
e * NT/2 + (NT / group / 2) * group + nt % (group / 2). An odd NT (E even)
lays the first NT - 1 n-tiles of each expert out so, with S = NT - 1 for NT
and (e / 2) NT + (e % 2) S/2 for e NT/2, and puts the last on domain e % 2
at local index (e / 2) NT + S. In the weight, its local granules lu * 2 KT + j,
j = 4 (m / 2) + 2 h + m % 2, hold B rows [tile_n/32 h, ... + tile_n/32)
x tile_k*8 B of k-tile m (half h, one wave's share). In the scale, its
2 KiB B-scale stages of k-tiles m sit at byte (lu * KT + m) * 2 KiB of the
domain's local granules, back to back. A small table, which the kernels take
as ``arg_loc_phase``, holds four 64-bit masks per unit id e * NT + nt: bit j
of the first is ``bit`` of the unit's B pair lu * 2 KT + j, of the second
``bit`` of its scale pair lu * KT * 2 KiB / 16 KiB + j, of the third ``bit``
of B pair lu * 2 KT + 64 + j (the fourth is zero). A tile's B and scale
addresses then follow from one table read and no page phases.
The k-tile pairs 2i, 2i + 1 of a half sit 32 KiB apart (q0 even keeps
them in pairs 2c, 2c + 1, which share a17 and a20), so a GEMM tiled
tile_n/2 x 2 tile_k reads the same layout (``b_placed=2``) with one TDM load
per wave and k-tile. Those two tilings are the only readers of a placed
weight: ``lookup`` raises for any other.
"""

import logging
import os
import weakref

import numpy as np
import torch

from .iod_loc1 import GRAN, PAGE, _probe, _run_bits, _scatter, _storage_unfit
from .iod_locality import is_packed_weight, is_placed
from .kernels.mega_moe_gfx1250.config import read_megakernel

logger = logging.getLogger("aiter")

SC_STAGE = 2048

# Like grouped IOD, retain the scale and phase table only while W is live.
_PLACED = {}


#: Table words (int32) per unit: the B, scale and second B masks, a zero.
TAB_WORDS = 8
#: B pairs a unit's masks cover.
B_MASK_PAIRS = 128


def supported(N, K, tile_n, tile_k, group=1, E=2) -> bool:
    """Whether a placed layout exists for this layout tiling and domain group."""
    kt = K // tile_k
    nt = N // tile_n
    # An odd NT pairs experts up and groups its first NT - 1 n-tiles.
    ns = nt - nt % 2
    return (
        tile_n * tile_k == 4 * GRAN
        and tile_n % 128 == 0
        and N % tile_n == 0
        and (nt % 2 == 0 or (E % 2 == 0 and ns > 0))
        and ns % group == 0
        and (group % 2 == 0 or (ns // group) % 2 == 0)
        and K % (2 * tile_k) == 0
        and 2 * kt <= B_MASK_PAIRS
        and kt * SC_STAGE // GRAN < 64
    )


def placed_ratio(layout, tile_n, tile_k):
    """``b_placed`` for a GEMM tiled tile_n x tile_k on ``layout``, or 0."""
    for r in (1, 2):
        if (tile_n * r, tile_k) == (layout[0], layout[1] * r):
            return r
    return 0


def _units(E, nt, group):
    """Domain and local index of every unit id e nt + n-tile."""
    u = np.arange(E * nt)
    e, n = u // nt, u % nt
    ns = nt - nt % 2
    gi, r = n // group, n % group
    d = gi & 1
    lu = gi // 2 * group + r
    ng = ns // group
    if ng % 2:
        last = gi == ng - 1
        d = np.where(last, r // (group // 2), d)
        lu = np.where(last, ng // 2 * group + r % (group // 2), lu)
    if nt == ns:
        return d, lu + e * (nt // 2)
    odd = n == ns
    base = e // 2 * nt
    d = np.where(odd, e & 1, d)
    lu = np.where(odd, base + ns, base + (e & 1) * (ns // 2) + lu)
    return d, lu


def _gather(units, order):
    """[2, n, 16 KiB]: ``units`` [unit, ...] picked per domain by ``order``."""
    out = units.new_empty((2, order.shape[1]) + tuple(units.shape[1:]))
    for d in range(2):
        torch.index_select(units, 0, order[d], out=out[d])
    return out.view(2, -1, GRAN)


#: Experts a rank with predecoded rows: 48 / 96 (EP8 / EP4) and EP4's EPLB copies.
_EP4_ROWS_EXPERTS = (*range(48, 57, 2), *range(96, 113, 2))


def _ep4_phase_rows(table, lu, nt, kt):
    """Local and helper indices for DSV4.1's 9/10 placed columns.

    The ordinary phase table stays at offset zero (other kernels read it).
    Each extra entry is four dwords: two B masks, a scale mask and the two
    16-bit origins, in B pairs and local scale stages. Even for a 64 KiB
    aligned, but not 128 KiB aligned, allocation the two *halves* of a B
    quartet can have different home phases. Only adjacent pairs share a bit.
    """
    masks = table.view(np.uint32)
    rows = np.zeros((len(lu), 4), dtype=np.uint32)
    stages = lu * kt
    for k in range(kt // 2):
        word = k // 8 if k < 16 else 4
        quartet = masks[:, word] >> (4 * (k % 8))
        for half in (0, 1):
            rows[:, half] |= ((quartet >> (2 * half)) & 1) << k
        scale_bit = ((stages & 7) + 2 * k) >> 3
        rows[:, 2] |= ((masks[:, 2] >> scale_bit.astype(np.uint32)) & 1) << k
    rows[:, 3] = (2 * stages) | (stages << 16)
    # The helper receives only this expert, not the sibling's first
    # four W13 units. W2 retains the sub-granule offset of its first scale.
    n = np.arange(len(lu)) % nt
    local = np.minimum((n // 4) * 2 + (n & 1), 4) * kt
    moved = rows.copy()
    moved[:, 3] = (2 * local) | ((local + ((stages - local) & 7)) << 16)
    return np.concatenate(
        (
            table,
            rows.view(np.int32).reshape(-1, TAB_WORDS),
            moved.view(np.int32).reshape(-1, TAB_WORDS),
        )
    )


def _place(w, w_scales, E, N, K, tile_n, tile_k, group):
    """Re-lay ``w`` / ``w_scales`` (contiguous uint8) in place; their phase table, or None."""
    nt, kt = N // tile_n, K // tile_k
    bstage = tile_n * tile_k // 2
    probes = []
    for t in (w, w_scales):
        phase, weak, agree, rotations = _probe(t)
        if phase is None:
            logger.warning(
                "[mega_iod_locality] workgroup classes off the IOD domain formula "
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
    d, lu = _units(E, nt, group)
    order = np.empty((2, E * nt // 2), dtype=np.int64)
    order[d, lu] = np.arange(E * nt)
    order = torch.from_numpy(order).to(w.device)
    b = w.reshape(E * nt, 2, rows, kt // 2, 2, bstage // (2 * rows))
    b = _gather(b.permute(0, 3, 1, 4, 2, 5), order)
    _scatter(w, b, probes[0][0], qb)
    del b
    # [unit, rows, KT, row] -> [unit, KT, 2 KiB stage].
    s = _gather(w_scales.reshape(E * nt, rows, kt, -1).permute(0, 2, 1, 3), order)
    _scatter(w_scales, s, probes[1][0], qs)
    del s
    # The same 64 pair bits as LOC1, with one domain per (expert, n-tile).
    domain = d[:, None]
    table = np.stack(
        [
            _run_bits(domain, lu * 2 * kt, 64, probes[0][0], qb),
            _run_bits(domain, lu * kt * SC_STAGE // GRAN, 64, probes[1][0], qs),
            _run_bits(domain, lu * 2 * kt + 64, 64, probes[0][0], qb),
            np.zeros(d.shape, dtype=np.uint64),
        ],
        1,
    ).view(np.int32)
    if (
        (
            E in _EP4_ROWS_EXPERTS
            or (E == 24 and os.environ.get("AITER_EP16_EPLB") == "1")
        )
        and (tile_n, tile_k, group) == (512, 128, 2)
        and (nt, kt) in ((9, 40), (10, 18))
        and read_megakernel()
        and os.environ.get("AITER_MOE_LOC", "0").strip() == "1"
    ):
        # Reuse the existing upload and lifetime: no second probe, weight
        # allocation, graph-time packing or per-launch host operation.
        table = _ep4_phase_rows(table, lu, nt, kt)
    torch.cuda.synchronize()
    logger.info(
        "[mega_iod_locality] placed weight %s in place for %dx%d tiles: %d + %d pages, "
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
# tile_k doubled (``placed_ratio``): GEMM1 runs 256 x 256 (or 512 x 128 on a
# _W13_TILE_BY_SHAPE layout), GEMM2 512 x 128 or 256 x 256. A domain group (two layout n-tiles)
# holds a cluster_n 2 GEMM1 cluster and a cluster_n 4 GEMM2 one at 256 x 256.
W13_TILE, W13_GROUP = (256, 256), 2
W2_TILE, W2_GROUP = (512, 128), 2
#: W13 layouts by (N, K) whose slots GEMM1 runs 512-wide n tiles: the
#: 512 x 128 layout serves those and 256 x 256 (b_placed 2). DSV4.1 Flash at
#: EP2 (9 n-tiles an expert, an odd NT), MoE alone, us a layer, 256 x 256 ->
#: 512 x 128 layout: 16 tokens per rank 104.3 -> 102.4, 128 213.6 -> 209.4,
#: 512 239.2 -> 232.4, 1024 275.4 -> 260.7 (unplaced 512 x 256: 266.0).
#: Compact reads it b_placed 2 and claims by domain (CLOC): unplaced ->
#: placed, 2048 322.9 -> 301.9, 4096 508.8 -> 490.0, 6144 673.8 -> 656.1.
_W13_TILE_BY_SHAPE = {(4608, 5120): (512, 128)}


def w13_tile(N: int, K: int) -> tuple:
    """Layout tiling ``place_w13`` uses for an N x K GEMM1 weight."""
    return _W13_TILE_BY_SHAPE.get((int(N), int(K)), W13_TILE)


#: W2 layouts by (N, K) where the tuned GEMM2 rows are 256 x 256 above decode.
#: DeepSeek-R1 EP4 (N 7168, K 2048): on the 512 x 128 layout those rows run
#: b_placed 2, 5-7% slower than unplaced at tpr 512-2048, while 256 x 256 is
#: ~1-3% faster than unplaced there and ~3% slower than 512 x 128 at tpr 64.
_W2_TILE_BY_SHAPE = {(7168, 2048): (256, 256)}


def w2_tile(N: int, K: int) -> tuple:
    """Layout tiling ``place_w2`` uses for an N x K GEMM2 weight."""
    return _W2_TILE_BY_SHAPE.get((int(N), int(K)), W2_TILE)


def mode() -> int:
    """Opt-in MegaMoE placement, independent of grouped MoE defaults."""
    m = os.environ.get("AITER_MOE_LOC", "0").strip() or "0"
    if m not in ("0", "1", "2", "3"):
        raise ValueError(f"AITER_MOE_LOC must be 0, 1, 2 or 3, got {m!r}")
    if m == "0":
        return 0
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return int(m) if get_gfx_runtime() == "gfx1250" else 0


def _register(weight, scale, experts_cnt, select_tile, group):
    if not is_packed_weight(weight, experts_cnt):
        return False
    E, N, packed_k = weight.shape
    K = packed_k * 2
    # Both probes and shape checks must succeed before _place overwrites B.
    if (
        scale.device != weight.device
        or scale.element_size() != 1
        or scale.numel() != E * N * (K // 32)
    ):
        return False
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("IOD placement must run before CUDA graph capture")
    tile = select_tile(N, K)
    if is_placed(weight):
        raise ValueError("cannot re-place a grouped MoE weight for MegaMoE")
    if weight.data_ptr() in _PLACED:
        lookup(weight, scale, N, K, *tile)
        return True
    why = None
    if not supported(N, K, *tile, group, E):
        why = f"no placed layout for {tile[0]}x{tile[1]} tiles in groups of {group}"
    elif not (weight.is_contiguous() and scale.is_contiguous()):
        why = "weight or scale is not contiguous"
    else:
        for name, t in (("weight", weight), ("scale", scale)):
            unfit = _storage_unfit(t)
            if unfit:
                why = f"its {name} {unfit}"
                break
    if why:
        logger.warning(
            "[mega_iod_locality] weight %s stays unplaced: %s", tuple(weight.shape), why
        )
        return False
    table = _place(
        weight.detach().view(torch.uint8),
        scale.detach().view(torch.uint8),
        E,
        N,
        K,
        *tile,
        group,
    )
    if table is None:
        return False
    key = weight.data_ptr()
    _PLACED[key] = (table, scale, N, K, tile, group)
    weakref.finalize(weight.untyped_storage(), _PLACED.pop, key, None)
    return True


def place_w13(w13: torch.Tensor, w13_scale: torch.Tensor, experts_cnt=None) -> bool:
    """Re-lay a shuffled GEMM1 weight and its scale IOD-placed, in place.

    ``w13`` / ``w13_scale`` are the outputs of ``moe_shuffle_weight`` /
    ``moe_shuffle_scale`` (GUGU, gate_up). On success both keep their storage,
    shape and dtype but hold the placed layout, which only the megakernel /
    S1F tilings that ``lookup`` serves can read. Call once per layer at
    weight-load time, outside CUDA graph capture. Returns False, leaving both
    untouched, when the shape has no placed layout, a storage is not 64 KiB
    aligned whole granule pairs, or the probe finds pages whose IOD home does
    not follow the address formula.
    """
    return _register(w13, w13_scale, experts_cnt, w13_tile, W13_GROUP)


def place_w2(w2: torch.Tensor, w2_scale: torch.Tensor, experts_cnt=None) -> bool:
    """``place_w13`` for the shuffled GEMM2 weight, laid out for ``w2_tile``:
    512 x 128 tiles (served to 256 x 256 as well) unless its shape has its
    own entry."""
    return _register(w2, w2_scale, experts_cnt, w2_tile, W2_GROUP)


def placed_tile(w):
    """Layout (tile_n, tile_k) of ``w`` if it was placed, else None."""
    if not _PLACED:
        return None
    hit = _PLACED.get(w.data_ptr())
    return None if hit is None else hit[4]


def lookup(w, w_scales, N, K, tile_n, tile_k):
    """(phase table, ``b_placed``, domain group) of ``w`` for a tile_n x tile_k
    GEMM, or (None, 0, 0) when ``w`` was not placed. Raises when ``w`` was
    placed but this GEMM cannot read it."""
    if not _PLACED:
        return None, 0, 0
    hit = _PLACED.get(w.data_ptr())
    if hit is None:
        return None, 0, 0
    table, scale, pn, pk, layout, group = hit
    r = placed_ratio(layout, tile_n, tile_k)
    if scale.data_ptr() != w_scales.data_ptr() or (pn, pk) != (N, K) or not r:
        raise ValueError(
            f"[mega_iod_locality] weight {tuple(w.shape)} is IOD-placed for N={pn} "
            f"K={pk} {layout[0]}x{layout[1]} tiles; a N={N} K={K} "
            f"{tile_n}x{tile_k} GEMM (or a different scale tensor) cannot read it"
        )
    return table, r, group
