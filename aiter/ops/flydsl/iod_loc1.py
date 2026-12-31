# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""LOC1 placement for tuned IOD weights and the Compact fallback.
The phase table stores per-column start offsets and B/scale home bits.
All staging is private until successful registration.
"""

import functools
import logging

import numpy as np
import torch

from .iod_locality import column_domains, fits, loc1_layout, register, supported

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
    from .kernels.iod.probe_loc1 import probe_windows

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
        from .kernels.iod.probe_loc1 import WIN

        out = carve(WIN, -(-nbytes // WIN) * WIN)
    return out


def _probe(t: torch.Tensor, npass: int = 4):
    from .kernels.iod.probe_loc1 import probe_phase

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


def _interleave(lay, stride, pair_k, b_phase, qb, scale_table, k4=False):
    """Interleave K panels of same-domain columns; scales retain their order."""
    panel = 2 if pair_k else 1
    if (lay.cdom < 0).any() or lay.KA % panel or (lay.per_domain // lay.KA) % stride:
        raise ValueError("incomplete K panels or split columns")
    start = lay.lu[:, :, 0]
    col = start // lay.KA
    base = (col // stride) * (stride * lay.KA) + (col % stride) * panel
    a = np.arange(lay.KA)
    phys = base[..., None] + (a // panel) * (stride * panel) + a % panel
    if k4:
        if lay.per_domain % 32 or pair_k:
            raise ValueError("K4 transpose needs complete 32-pair slabs")
        # 9939 transpose_k4: swap the two N and K lane bits within each MiB.
        phys = (phys & ~27) | ((phys & 3) << 3) | ((phys >> 3) & 3)
    d = lay.dom[:, :, 0]
    bits = granule_bit(d[..., None], phys, b_phase, qb)
    mask = (bits.astype(np.uint64) << a.astype(np.uint64)).sum(-1, dtype=np.uint64)
    tab = np.zeros_like(scale_table)
    tab[..., 0] = base
    tab[..., 1] = start
    tab[..., 2] = np.where(d == 0, scale_table[..., 8], scale_table[..., 9])
    tab[..., 3] = mask.astype(np.uint32).view(np.int32)
    tab[..., 4] = (mask >> np.uint64(32)).astype(np.int32)
    order = np.empty((2, lay.per_domain), dtype=np.int64)
    order[lay.dom.ravel(), phys.ravel()] = np.arange(phys.size)
    return tab, order


@functools.lru_cache(maxsize=16)
def contiguous_k4_table(e, n, k):
    """Host LOC1 reader table for a contiguous [B | scales] allocation.

    Keep the page origin fixed at B. The scale range can start mid-page,
    e.g. EP16 W2 starts its scales at 135 MiB. Cache only host metadata;
    each device copy is owned by its registered weight.
    """
    lay = Layout(e, n, k)
    size = e * n * k // 2
    pages = np.arange((size + size // 16 + PAGE - 1) // PAGE)
    phase = ((pages >> 2) ^ (pages >> 5) ^ 1) & 1
    scales = table(lay, phase, 0, phase, lay.per_domain)
    tab, _ = _interleave(lay, 8, False, phase, 0, scales, k4=True)
    return torch.from_numpy(tab.reshape(-1))


def _place(w, w_scales, E, N, K, *, stride=0, pair_k=False, group=GROUP, k4=False):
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
    lay = Layout(E, N, K, group=group)
    qb, qs = ((t.data_ptr() % PAGE) // (2 * GRAN) for t in (w, w_scales))
    # Units (e, c, a) of each domain in local order, gathered from the
    # [e, c, row, a, row bytes] views into one temporary, which w takes back.
    order = lay.order()
    tab = table(lay, probes[0][0], qb, probes[1][0], qs)
    b_order = order
    if stride:
        tab, b_order = _interleave(lay, stride, pair_k, probes[0][0], qb, tab, k4)
    for t, rows, row_b, q, ph in (
        (w, ROWS, ROW_B, qb, probes[0][0]),
        (w_scales, SUPERS, SC_ROW_B, qs, probes[1][0]),
    ):
        v = t.view(E, lay.NC, rows, lay.KA, row_b)
        idx = [
            [
                torch.from_numpy(i).to(w.device)
                for i in np.unravel_index(o, lay.dom.shape)
            ]
            for o in (b_order if t is w else order)
        ]
        units = t.new_empty((2, order.shape[1], rows, row_b))
        for d, (e, c, a) in enumerate(idx):
            units[d] = v[e, c, :, a, :]
        _scatter(t, units.view(2, -1, GRAN), ph, q)
        del units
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
    result = torch.from_numpy(np.ascontiguousarray(tab).reshape(-1)).to(w.device)
    result.iod_code = 2 + stride + (128 if k4 else 64 if pair_k else 0)
    result.iod_group = group
    return result


def try_place(raw_w, raw_s, e, interleave):
    from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight

    # Never mutate the caller's raw inputs. Failure even after scattering B
    # must leave them available for an ordinary stock shuffle.
    kwargs = {
        "is_guinterleave": interleave,
        "gate_up": interleave,
        "alloc": aligned_empty,
    }
    w = moe_shuffle_weight(raw_w, e, **kwargs)
    scale = moe_shuffle_scale(raw_s, e, **kwargs)
    n, k = raw_w.shape[1], 2 * raw_w.shape[2]
    if _storage_unfit(w) or _storage_unfit(scale):
        return None
    layout = loc1_layout(e, n, k)
    tab = _place(
        w.view(torch.uint8),
        scale.view(torch.uint8),
        e,
        n,
        k,
        stride=layout.stride,
        pair_k=layout.panel == 2,
        group=layout.group,
        k4=layout.panel == 4,
    )
    if tab is None:
        return None
    register(w, scale, n, k, phase=tab, w13=interleave)
    return w, scale
