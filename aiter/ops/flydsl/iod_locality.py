# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""IOD-local placement of MoE GEMM weights on gfx1250 (SPX + NPS1).

A 16 KiB granule at ``addr`` is homed on IOD domain
``a14 ^ a17 ^ a20 ^ phase[addr >> 21]``; the per-2 MiB-page phase is
physical, so it is probed once per allocation (``kernels/iod/probe``).
Workgroup b runs on domain ``((b + c) % 8) >= 4``, c the rotation of its
launch, which the kernels read at run time (``launch_rotation``,
``kernels/iod/device``).

``place`` (``aiter.ops.shuffle.moe_shuffle_weight_scale``, at weight-load
time) re-lays a preshuffled weight ([E, N/16, K*8] bytes: 16 n rows per row
group, k element k at bytes [8 k, 8 k + 8)) and its n32k4 scales
([E, N/32, K] bytes, 128 B per super-row and 128-k block) in their own
storage, in one layout every grouped-MoE tiling reads. Its unit (expert e,
column c, k-block a) is n rows [256 c, 256 c + 256) x k
[128 a, 128 a + 128), the row groups' 1 KiB pieces back to back, one 16 KiB
granule; its scales are the column's 8 super-rows' 128 B pieces, 1 KiB. A
tile_n x tile_k tile, tile_k a multiple of 128 and tile_n a multiple of 256 or
a divisor of it, is whole units or one contiguous row range of each.

A column's units are on one domain. Runs of ``GROUP`` columns of an expert
alternate domains (``column_domains``); the last runs balance: when the run
count is odd the last run and the leftover columns, else the leftover
columns, split in half, an odd middle column's k-blocks alternating domains.
Each domain's units are numbered in (e, c, a) order: its local granule lu
holds B unit lu, its local scale bytes [lu KiB, lu KiB + 1 KiB) the unit's
scales. Local granule g of domain d in a storage that starts q0 granule pairs
into its first 2 MiB page is the storage's granule 2 g + bit,
bit = (d ^ phase[q / 64] ^ (k >> 2) ^ (k >> 5)) & 1, q = g + q0, k = q % 64.
A storage must start on a 64 KiB boundary, and the probe needs a 256 KiB
window of its allocation on every page it touches. The caching allocator only
aligns segment starts (a tensor carved from a reused block is 512 B aligned),
so ``moe_shuffle_weight_scale`` shuffles into ``aligned_empty`` storage; a
tensor that still does not fit is first moved to such a copy, which the
caller's tensor is rebound to (``_aligned_copy``).

The phase table the kernels take as ``arg_loc_phase`` holds ``ENTRY`` int32
per (e, c): the column's first local index on each domain (-1 where it has
none), whether it is split, and the granule bits of its B and scale runs, so
a tile's addresses follow from one entry per column and no page phases.
"""

import logging
import weakref

import numpy as np
import torch

logger = logging.getLogger("aiter")

GRAN = 16384
PAGE = 2 << 20
PAIRS_PER_PAGE = PAGE // GRAN // 2
UNIT_N, UNIT_K = 256, 128
ROWS = UNIT_N // 16
SUPERS = UNIT_N // 32
ROW_B = UNIT_K * 8
SC_ROW_B = UNIT_K
SC_UNIT = SUPERS * SC_ROW_B
SC_PER_GRAN = GRAN // SC_UNIT
# Columns per domain run: a 1024-wide cluster span (512 x 2 or 256 x 4) reads
# one domain.
GROUP = 4
# Table entry, int32 words: start0, start1, split, 0, B bits of the domain-0
# run (lo, hi), of the domain-1 run (lo, hi), scale bits of each run, 6 spare.
ENTRY = 16

# Placed weight address -> (phase table, scale, N, K). The entry keeps the
# placed scale alive while the weight's storage lives, and is dropped when
# that storage is freed, before its address can be reused.
_PLACED = {}


def _drop(key, entry) -> None:
    if _PLACED.get(key) is entry:
        del _PLACED[key]


def supported(N, K) -> bool:
    """Whether a weight of N x K per expert has a placed layout."""
    if not (N % UNIT_N == 0 and K % UNIT_K == 0 and K // UNIT_K <= 64):
        return False
    # A split column's k-blocks alternate domains: an odd count of them leaves
    # the domains a unit apart per expert.
    return (K // UNIT_K) % 2 == 0 or not (column_domains(N // UNIT_N) < 0).any()


def fits(E, N, K) -> bool:
    """Whether E experts' scale units (1 KiB each) fill whole granule pairs on
    each domain; the B units (one granule each) then do too."""
    return (E * (N // UNIT_N) * (K // UNIT_K)) % (2 * SC_PER_GRAN) == 0


def readable(tile_n, tile_k) -> bool:
    """Whether a grouped GEMM tiled tile_n x tile_k reads the placed layout."""
    return tile_k % UNIT_K == 0 and (
        tile_n % UNIT_N == 0 or (UNIT_N % tile_n == 0 and tile_n % 32 == 0)
    )


def column_domains(nc, group=GROUP):
    """[nc] domain of each column (0, 1), -1 for a split column; balanced."""
    group = max(1, min(group, nc))
    dom = (np.arange(nc) // group) & 1
    full = nc // group
    tail0 = (full - 1) * group if full % 2 else full * group
    tail = nc - tail0
    if tail:
        half = tail // 2
        dom[tail0 : tail0 + half] = 0
        dom[tail0 + tail - half :] = 1
        if tail % 2:
            dom[tail0 + half] = -1
    return dom


def domain_tile(t, d, n_mu, nt, run, cn, sel):
    """(m-unit, first n-tile) of task t of domain d's persistent schedule.

    n-tiles come ``run`` (a power of two, a multiple of ``cn``) to a domain
    run; clusters of ``cn`` n-tiles, n fastest within an m-unit. Domain d takes
    the clusters of its runs, then its half of the balancing tail (first half
    domain 0), and m-units in turn of a middle tail cluster. ``sel(c, a, b)``
    is ``a if c else b`` for the caller's integer type; ``nt`` may be traced.
    Returns also the task count of domain d.
    """
    full = nt // run
    nreg = full - (full & 1)
    tu = (nt - nreg * run) // cn
    ru = run // cn
    creg = (nreg >> 1) * ru
    own = creg + (tu >> 1)
    shared = tu & 1
    tasks = n_mu * own + shared * ((n_mu + 1 - d) >> 1)
    own1 = sel(own > 0, own, own * 0 + 1)
    mu = t // own1
    c = t - mu * own1
    r = c // ru
    n_reg = ((r << 1) + d) * run + (c - r * ru) * cn
    n_tail = nreg * run + (d * (tu - (tu >> 1)) + c - creg) * cn
    n_own = sel(c < creg, n_reg, n_tail)
    is_shared = t >= n_mu * own
    k = t - n_mu * own
    mu = sel(is_shared, (k << 1) + d, mu)
    n = sel(is_shared, nreg * run + (tu >> 1) * cn, n_own)
    return mu, n, tasks


def schedule_run(tile_n, cn, group=GROUP):
    """n-tiles per domain run of a tile_n-wide, cn-cluster schedule."""
    return max(max(1, group * UNIT_N // tile_n), cn)


def schedule_fits(tile_n, cn, group=GROUP) -> bool:
    """Whether ``domain_tile`` covers a tile_n-wide, cn-cluster grid: its runs
    must be whole clusters (not so for cn = 3 below tile_n 512)."""
    return schedule_run(tile_n, cn, group) % cn == 0


class Layout:
    """Unit domains and local indices of E experts' N x K weight (numpy)."""

    def __init__(self, E, N, K, group=GROUP):
        assert supported(N, K), (N, K)
        assert fits(E, N, K), "scales must fill whole granule pairs"
        self.E, self.N, self.K, self.group = E, N, K, group
        self.NC, self.KA = N // UNIT_N, K // UNIT_K
        self.cdom = column_domains(self.NC, group)
        a = np.arange(self.KA)
        dom = np.where(self.cdom[:, None] >= 0, self.cdom[:, None], a[None, :] & 1)
        dom = np.broadcast_to(dom, (E, self.NC, self.KA)).reshape(-1)
        lu = np.empty_like(dom)
        for d in range(2):
            sel = dom == d
            lu[sel] = np.arange(int(sel.sum()))
        self.dom = dom.reshape(E, self.NC, self.KA)
        self.lu = lu.reshape(E, self.NC, self.KA)
        self.per_domain = int((dom == 0).sum())
        assert 2 * self.per_domain == dom.size

    def order(self):
        """[2, per_domain] unit ids (e NC KA + c KA + a) of each domain by lu."""
        o = np.empty((2, self.per_domain), dtype=np.int64)
        o[self.dom.reshape(-1), self.lu.reshape(-1)] = np.arange(self.dom.size)
        return o

    def starts(self):
        """[E, NC, 2] first local index of each column on each domain, or -1."""
        st = np.full((self.E, self.NC, 2), -1, dtype=np.int64)
        for d in range(2):
            m = self.dom == d
            first = np.take_along_axis(self.lu, np.argmax(m, 2)[..., None], 2)[..., 0]
            st[..., d] = np.where(m.any(2), first, -1)
        return st


def granule_bit(d, g, phase, q0):
    """Which granule of local granule g's pair is domain d's."""
    q = np.asarray(g) + q0
    k = q % PAIRS_PER_PAGE
    ph = phase[np.minimum(q // PAIRS_PER_PAGE, phase.size - 1)]
    return (np.asarray(d) ^ ph ^ (k >> 2) ^ (k >> 5)) & 1


def _run_bits(d, g0, n, phase, q0):
    """[...] uint64: bit j = granule_bit of local granule g0 + j, j < n <= 64."""
    j = np.arange(64)
    g0, n = np.asarray(g0)[..., None], np.asarray(n)[..., None]
    bits = granule_bit(d, np.maximum(g0, 0) + j, phase, q0).astype(np.uint64)
    bits = np.where((j < n) & (g0 >= 0), bits, np.uint64(0))
    return (bits << j.astype(np.uint64)).sum(-1, dtype=np.uint64)


def table(lay: Layout, b_phase, b_q0, s_phase, s_q0):
    """[E, NC, ENTRY] int32 (see the module docstring)."""
    st = lay.starts()
    t = np.zeros((lay.E, lay.NC, ENTRY), dtype=np.uint32)
    t[..., 0:2] = st.astype(np.uint32)
    t[..., 2] = (lay.cdom < 0).astype(np.uint32)[None, :]
    for d in range(2):
        n = (lay.dom == d).sum(2)
        bm = _run_bits(d, st[..., d], n, b_phase, b_q0)
        t[..., 4 + 2 * d] = (bm & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        t[..., 5 + 2 * d] = (bm >> np.uint64(32)).astype(np.uint32)
        s0 = np.where(st[..., d] >= 0, st[..., d] * SC_UNIT // GRAN, -1)
        s1 = ((st[..., d] + n) * SC_UNIT - 1) // GRAN
        sm = _run_bits(d, s0, s1 - s0 + 1, s_phase, s_q0)
        t[..., 8 + d] = sm.astype(np.uint32)
    return t.view(np.int32)


def unit_offsets(entry, a):
    """(domain, B byte offset, scale byte offset) of k-block ``a`` of a column
    from its table entry, the arithmetic the kernels do."""
    e = entry.view(np.uint32).astype(np.int64)
    split = e[2] != 0
    d = (a & 1) if split else int(e[0] == 0xFFFFFFFF)
    j = (a >> 1) if split else a
    g = e[d] + j
    mb = int(e[4 + 2 * d]) | (int(e[5 + 2 * d]) << 32)
    b_off = (2 * g + ((mb >> j) & 1)) * GRAN
    sg = g * SC_UNIT // GRAN
    sbit = (int(e[8 + d]) >> (sg - e[d] * SC_UNIT // GRAN)) & 1
    s_off = (2 * sg + sbit) * GRAN + (g * SC_UNIT) % GRAN
    return d, b_off, s_off


# ---- device placement ----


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
    from .kernels.iod.probe import probe_windows

    nbytes = t.numel() * t.element_size()
    if t.data_ptr() % (4 * GRAN):
        return f"starts {t.data_ptr() % (4 * GRAN)} B past a 64 KiB boundary"
    if nbytes % (2 * GRAN):
        return f"{nbytes} B is not whole 32 KiB granule pairs"
    if probe_windows(t.data_ptr(), nbytes, *_span(t)) is None:
        return "a page it touches has no 256 KiB of its allocation to probe"
    return None


def aligned_empty(shape, dtype, device=None) -> torch.Tensor:
    """An uninitialized contiguous tensor ``place`` takes as it is: 64 KiB
    aligned, with a probe window of its allocation on every page it touches.

    The first try costs at most 64 KiB more than the tensor; when the caching
    allocator puts it where a page lacks a window, the second is 256 KiB
    aligned and padded to whole windows, so every page it touches has one of
    its own bytes (at most 512 KiB more)."""
    elem = torch.empty(0, dtype=dtype).element_size()
    nbytes = int(np.prod(shape, dtype=np.int64)) * elem

    def carve(align, size):
        raw = torch.empty(size + align, dtype=torch.uint8, device=device)
        off = (-raw.data_ptr()) % align
        return raw[off : off + nbytes].view(dtype).view(shape)

    out = carve(4 * GRAN, nbytes)
    if nbytes % (2 * GRAN) == 0 and _storage_unfit(out) is not None:
        from .kernels.iod.probe import WIN

        out = carve(WIN, -(-nbytes // WIN) * WIN)
    return out


def _aligned_copy(t: torch.Tensor) -> torch.Tensor:
    """A copy of contiguous ``t`` (shape, dtype, device and bytes) in
    ``aligned_empty`` storage."""
    out = aligned_empty(t.shape, t.dtype, t.device)
    out.view(-1).view(torch.uint8).copy_(t.detach().reshape(-1).view(torch.uint8))
    return out


def _probe(t: torch.Tensor, npass: int = 4):
    from .kernels.iod.probe import probe_phase

    torch.cuda.synchronize()
    return probe_phase(t.view(torch.uint8).view(-1), npass, _span(t))


def _scatter(dst: torch.Tensor, units: torch.Tensor, phase, q0) -> None:
    """Write ``units`` [2, n, 16 KiB] (domain, local granule) into ``dst``'s
    granules; ``q0`` granule pairs precede ``dst`` in its first page."""
    g = np.arange(units.shape[1])
    dg = dst.view(-1, GRAN)
    for d in range(2):
        ids = torch.from_numpy(2 * g + granule_bit(d, g, phase, q0))
        dg[ids.to(dst.device)] = units[d]


def _place(w, w_scales, E, N, K):
    """Re-lay ``w`` / ``w_scales`` (contiguous uint8) in place; their phase
    table, or None."""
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
    lay = Layout(E, N, K)
    qb, qs = ((t.data_ptr() % PAGE) // (2 * GRAN) for t in (w, w_scales))
    # Units (e, c, a) of each domain in local order, gathered from the
    # [e, c, row, a, row bytes] views into one temporary, which w takes back.
    order = lay.order()
    idx = [
        [torch.from_numpy(i).to(w.device) for i in np.unravel_index(o, lay.dom.shape)]
        for o in order
    ]
    for t, rows, row_b, q, ph in (
        (w, ROWS, ROW_B, qb, probes[0][0]),
        (w_scales, SUPERS, SC_ROW_B, qs, probes[1][0]),
    ):
        v = t.view(E, lay.NC, rows, lay.KA, row_b)
        units = t.new_empty((2, order.shape[1], rows, row_b))
        for d, (e, c, a) in enumerate(idx):
            units[d] = v[e, c, :, a, :]
        _scatter(t, units.view(2, -1, GRAN), ph, q)
        del units
    tab = table(lay, probes[0][0], qb, probes[1][0], qs)
    torch.cuda.synchronize()
    logger.info(
        "[iod_locality] placed weight %s in place: %d + %d pages, weak %d + %d, "
        "class agreement >= %.3f, launch rotations %s",
        tuple(w.shape),
        probes[0][0].size,
        probes[1][0].size,
        probes[0][1],
        probes[1][1],
        min(p[2].min() for p in probes),
        probes[0][3],
    )
    return torch.from_numpy(np.ascontiguousarray(tab).reshape(-1)).to(w.device)


def mode() -> int:
    """1 on gfx1250 (place the MoE weights at load time and run the
    domain-parity persistent schedule on the IOD-local B), 0 elsewhere or with
    ``AITER_IOD_PLACE=0``: placed weights are readable only by the gfx1250
    grouped MoE, so the switch keeps every other path open."""
    import os

    from aiter.jit.utils.chip_info import get_gfx_runtime

    if os.environ.get("AITER_IOD_PLACE", "1") == "0":
        return 0
    return 1 if get_gfx_runtime() == "gfx1250" else 0


def is_packed_weight(weight: torch.Tensor, experts_cnt=None) -> bool:
    """IOD units describe only [E, N, K/2] MXFP4 (also passed as bytes)."""
    return (
        weight.ndim == 3
        and weight.numel() > 0
        and weight.dtype in (torch.uint8, getattr(torch, "float4_e2m1fn_x2", None))
        and (experts_cnt is None or experts_cnt == weight.shape[0])
    )


def place(weight: torch.Tensor, scale: torch.Tensor, experts_cnt=None) -> bool:
    """Re-lay a shuffled MoE weight and its n32k4 scale IOD-placed, in place.

    ``weight`` / ``scale`` are one stage's, shuffled by
    ``moe_shuffle_weight_scale``, which calls this. On success both keep their
    shape and dtype but hold the placed layout, which only the gfx1250 grouped
    MoE / S1F GEMMs read (``lookup``); one whose storage does not start on a
    64 KiB boundary is rebound (``.data``) to a 64 KiB-aligned copy, its old
    storage released, so the caller must not hold other views of it. Call once
    per layer at weight-load time, outside CUDA graph capture. Returns False,
    leaving both untouched, when the shape has no placed layout, a storage is
    not whole granule pairs, or the probe finds pages whose IOD home does not
    follow the address formula.
    """
    # Validate both views before probing: _place scatters the weight before
    # reshaping the scale, so a late scale error would corrupt the pair.
    if not is_packed_weight(weight, experts_cnt):
        return False
    E, N, packed_k = weight.shape
    K = packed_k * 2
    if (
        scale.device != weight.device
        or scale.dtype not in (torch.uint8, getattr(torch, "float8_e8m0fnu", None))
        or scale.shape != (E, N // 32, K)
    ):
        return False
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("IOD placement must run before CUDA graph capture")
    hit = _PLACED.get(weight.data_ptr())
    if hit is not None:
        return hit[1].data_ptr() == scale.data_ptr() and hit[2:] == (N, K)
    why = None
    # The storages placed: the tensors' own, or a 64 KiB-aligned copy of one
    # that is not (the bytes must still be whole granule pairs).
    use = [weight.detach(), scale.detach()]
    if not supported(N, K):
        why = f"no placed layout for N={N} K={K}"
    elif not fits(E, N, K):
        why = f"{E} experts' scales do not fill whole granule pairs"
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
    tab = _place(use[0].view(torch.uint8), use[1].view(torch.uint8), E, N, K)
    if tab is None:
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
    key = weight.data_ptr()
    entry = (tab, use[1], N, K)
    _PLACED[key] = entry
    weakref.finalize(use[0].untyped_storage(), _drop, key, entry)
    return True


def is_placed(w) -> bool:
    return bool(_PLACED) and w.data_ptr() in _PLACED


def _legacy_mega_place(which, weight, scale, experts_cnt):
    # Older ATOM loaders call these two names after checking mode(), which
    # now defaults on for grouped MoE. Never opt those callers into MegaMoE's
    # incompatible layout implicitly, or register a storage in both tables.
    from . import mega_iod_locality

    if not mega_iod_locality.mode():
        return False
    if is_placed(weight):
        raise ValueError("cannot re-place a grouped MoE weight for MegaMoE")
    return getattr(mega_iod_locality, which)(weight, scale, experts_cnt)


def place_w13(w13, w13_scale, experts_cnt=None) -> bool:
    """Compatibility entry point for ATOM before the MegaMoE registry split."""
    return _legacy_mega_place("place_w13", w13, w13_scale, experts_cnt)


def place_w2(w2, w2_scale, experts_cnt=None) -> bool:
    """Compatibility entry point for ATOM before the MegaMoE registry split."""
    return _legacy_mega_place("place_w2", w2, w2_scale, experts_cnt)


def lookup(w, w_scales, N, K, tile_n, tile_k):
    """(phase table, 1, GROUP) of ``w`` for a tile_n x tile_k GEMM, or
    (None, 0, 0) when ``w`` was not placed. Raises when ``w`` was placed but
    this GEMM cannot read it."""
    if not _PLACED:
        return None, 0, 0
    hit = _PLACED.get(w.data_ptr())
    if hit is None:
        return None, 0, 0
    tab, scale, pn, pk = hit
    why = None
    if scale.data_ptr() != w_scales.data_ptr():
        why = "the scale tensor is not the one placed with it"
    elif (pn, pk) != (N, K):
        why = f"it is placed for N={pn} K={pk}, not N={N} K={K}"
    elif not readable(tile_n, tile_k):
        why = f"a {tile_n}x{tile_k} tile does not read 256 x 128 units"
    elif N % tile_n:
        why = f"tile_n {tile_n} does not divide N={N}"
    elif K % tile_k:
        why = f"tile_k {tile_k} does not divide K={K}"
    if why:
        raise ValueError(
            f"[iod_locality] weight {tuple(w.shape)} is IOD-placed and this "
            f"GEMM cannot read it: {why} (AITER_IOD_PLACE=0 at load time keeps "
            "the shuffled layout)"
        )
    return tab, 1, GROUP
