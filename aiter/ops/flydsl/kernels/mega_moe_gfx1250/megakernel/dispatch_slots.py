# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""slots' dispatch (phase 1. of the package docstring): one wave per
route reserves its destination slot and writes the row there; the
reserved signal (EARLY) and the W1 prefetch."""

from __future__ import annotations

import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.rocdl import ballot, ds_bpermute, readlane
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import communication_ops_utils as comm_ops
from aiter.ops.flydsl.kernels.buffer_ops import (
    buffer_load,
    buffer_store,
    create_buffer_resource_from_addr,
)
from aiter.ops.flydsl.kernels.iod.device import launch_rotation
from aiter.ops.flydsl.kernels.quant_utils import (
    emit_cvt_scalef32_pk8_fp4_bf16,
    emit_mx_e8m0_scale,
)
from aiter.utility.mx_types import MX_DEFAULT_ROUND_MODE as _MX_ROUND_UP
from aiter.utility.mx_types import MxDtypeInt as _MxDtype

from ..config import _WAVE_SIZE as WAVE
from ..config import route_weight_bits
from ..s1f_stage1 import (
    _OOB,
    SCOPE_DEV,
    SCOPE_SYS,
    _buffer_atomic_add_ret,
    _rawbar,
    _uniform,
)
from .protocol import (
    AMAX_FLOOR,
    CTL_ERR,
    CTL_TALLY,
    FLAG_STRIDE,
    GATE_SLEEP,
    GATE_STRIDE,
    PREF_DEPTH,
    RUN_STRIDE,
    _load_i32_dev,
    _popc_i32,
    device_fn,
)


@device_fn
def reserve_grouped(kc, n_routes):
    """Decode: one CTA reserves all nonempty local expert runs.

    Wave d issues the three 32-expert groups for peer d before consuming
    any base. A hot expert now sees at most four remote atomic additions
    over the whole job, not one for each token. The other CTAs quantize
    while the reservations are in flight. The slot path doesn't use the
    compact send gates: use the first 256 lines for visibility, then one
    word per route. Keep the two peer signals (reserved vs. delivered).
    """
    bid, tid, lane, wave = kc.bid, kc.tid, kc.lane, kc.wave
    ar, par, gen, rank = kc.ar, kc.par, kc.gen, kc.rank
    ctl, peer_va, ctrl = kc.rsrc_ctl, kc.peer_va, kc.off_ctl
    gate, rounds = kc.GATE_S, (kc.DEST_STRIDE + 127) // 128
    if bid == fx.Int32(1):
        bases = ar + fx.Int32(384 * 4)
        ids = create_buffer_resource_from_addr(
            kc.addr_ids, num_records_bytes=kc.DEST_STRIDE * 4
        )
        # Load the ids before clearing the histogram; a missing last
        # element uses the bounded OOB mask and never reserves a row.
        values = []
        for j in range_constexpr(rounds):
            r = tid + fx.Int32(j * 128)
            idx = fx.Int32((r < n_routes).select(r, fx.Int32(0)))
            v = fx.Int32(
                buffer_load(ids, idx, vec_width=1, dtype=T.i32, mask=r < n_routes)
            )
            values.append(v)
        for j in range_constexpr(3):
            comm_ops.store_i32_lds(
                fx.Int64(ar + (tid + fx.Int32(128 * j)) * fx.Int32(4)), 0
            )
        _rawbar()
        positions = []
        for j in range_constexpr(rounds):
            r = tid + fx.Int32(j * 128)
            v = values[j]
            live = (r < n_routes) & (v >= fx.Int32(0)) & (v < fx.Int32(384))
            e = fx.Int32(live.select(v, fx.Int32(0)))
            local = fx.Int32(
                comm_ops.atomic_add_lds(
                    fx.Int64(ar + e * fx.Int32(4)),
                    fx.Int32(live.select(fx.Int32(1), fx.Int32(0))),
                )
            )
            positions.append((e, local))
        _rawbar()
        remote = create_buffer_resource_from_addr(
            peer_va(wave, ctrl), num_records_bytes=kc.SRC_OFF
        )
        pending = []
        for j in range_constexpr(3):
            le = lane + fx.Int32(32 * j)
            e = wave * fx.Int32(96) + le
            n = fx.Int32(comm_ops.load_i32_lds(fx.Int64(ar + e * fx.Int32(4))))
            addr = (par * fx.Int32(kc.EPR_PAD) + le) * fx.Int32(RUN_STRIDE * 4)
            pending.append(
                _buffer_atomic_add_ret(
                    remote,
                    fx.Int32((n != fx.Int32(0)).select(addr, fx.Int32(_OOB))),
                    n,
                    SCOPE_SYS,
                )
            )
        for j in range_constexpr(3):
            e = wave * fx.Int32(96) + lane + fx.Int32(32 * j)
            comm_ops.store_i32_lds(fx.Int64(bases + e * fx.Int32(4)), pending[j])
        _rawbar()
        # The remote atomics have returned. CTA 0 of each destination
        # can compute its plan while we publish the local per-route bases.
        if tid < fx.Int32(4):
            comm_ops.store_i32_global_system_monotonic(
                peer_va(tid, ctrl + kc.RS_OFF + rank * FLAG_STRIDE), gen
            )
        for j in range_constexpr(rounds):
            e, local = positions[j]
            base = fx.Int32(comm_ops.load_i32_lds(fx.Int64(bases + e * fx.Int32(4))))
            r = tid + fx.Int32(j * 128)
            buffer_store(
                base + local,
                ctl,
                fx.Int32(gate + 256 * GATE_STRIDE) + r,
                mask=r < n_routes,
                cache_modifier=SCOPE_DEV,
            )
        rocdl.s_wait_storecnt(0)
        _rawbar()
        for j in range_constexpr(2):
            block = tid + fx.Int32(128 * j)
            buffer_store(
                gen,
                ctl,
                fx.Int32(gate) + block * fx.Int32(GATE_STRIDE),
                mask=block < fx.Int32(2 + (kc.DEST_STRIDE + 3) // 4),
                cache_modifier=SCOPE_DEV,
            )
        rocdl.s_wait_storecnt(0)


#: slots, one reservation per hot (destination, expert): CTA c's gate line
#: holds the generation at word 0 and its waves' row offsets from word 4 on.
RESERVE_ROUNDS = (GATE_STRIDE - 4) // 4


def reserve_lds(experts, routes):
    """LDS of the counting CTA: three words an expert and one a route."""
    return 4 * (3 * int(experts) + int(routes))


#: Ids each CTA samples to tell a hot expert, and the rows (over all
#: ranks, extrapolated from this one's sample) that make one hot.
SAMPLE_IDS = 512
HOT_ROWS = 200
#: A step with fewer routes on this rank reserves every slot alone.
RESERVE_MIN_ROUTES = 768


@device_fn
def load_sample(kc, addr_ids):
    """Clear this CTA's histogram and issue its loads of the sample, ahead of
    the entry ticket's round trip: blocks of 32 ids (a cache line), spread
    evenly over the routes. Every CTA counts the same ids, so the senders and
    CTA 1 agree on the hot set. The ticket's barrier separates the clears from
    count_sample's additions."""
    tid, n_routes = kc.tid, kc.tok * fx.Int32(kc.K)
    for j in range_constexpr((kc.E + 127) // 128):
        comm_ops.store_i32_lds(
            fx.Int64(kc.ar + (tid + fx.Int32(128 * j)) * fx.Int32(4)), 0
        )
    # Sized: a step of few routes reads zeros past its end.
    ids = create_buffer_resource_from_addr(
        addr_ids, num_records_bytes=n_routes * fx.Int32(4)
    )
    few = n_routes < fx.Int32(RESERVE_MIN_ROUTES)
    routes = fx.Int32(few.select(fx.Int32(RESERVE_MIN_ROUTES), n_routes))
    step = (routes - fx.Int32(32)) // fx.Int32(SAMPLE_IDS // 32 - 1)
    at = (tid >> fx.Int32(3)) * step + (tid & fx.Int32(7)) * fx.Int32(4)
    return fx.Vector(buffer_load(ids, at, vec_width=4, dtype=T.i32))


@device_fn
def count_sample(kc, sample):
    """The loaded sample into the CTA's histogram at ``kc.ar``."""
    for i in range_constexpr(4):
        v = fx.Int32(sample[i])
        live = (v >= fx.Int32(0)) & (v < fx.Int32(kc.E))
        comm_ops.atomic_add_lds(
            fx.Int64(kc.ar + fx.Int32(live.select(v, fx.Int32(0))) * fx.Int32(4)),
            fx.Int32(live.select(fx.Int32(1), fx.Int32(0))),
        )
    _rawbar()


def _is_hot(kc, expert, n_routes):
    """Whether the sample makes ``expert`` hot."""
    hits = fx.Int32(comm_ops.load_i32_lds(fx.Int64(kc.ar + expert * fx.Int32(4))))
    return hits * n_routes * fx.Int32(kc.npes) >= fx.Int32(HOT_ROWS * SAMPLE_IDS)


#: CTAs 0 (the plan) and 1 (the reservations) send no rows: the plan is laid
#: out while the others' rows are in flight.
RESERVE_CTAS = 2


@device_fn
def reserve_runs(kc, n_routes):
    """CTA 1 counts this rank's routes to the hot experts in LDS, reserves
    each one's run with one remote atomic, and hands its routes their slots.

    A hot expert's counter then takes one addition per source rank, not one
    per route: serialized, those held back both the hot rows and the counts
    the plan waits for. A route to any other expert reserves its own slot at
    once, as without this. Both add to the same counter, so each rank picks
    its hot set from its own ids alone.
    """
    bid, tid, lane, wave = kc.bid, kc.tid, kc.lane, kc.wave
    par, gen, E, EPR, G = kc.par, kc.gen, kc.E, kc.EPR, kc.G
    ctl, gate, peer_va = kc.rsrc_ctl, kc.GATE_S, kc.peer_va
    off_ctl, pad = kc.off_ctl, kc.EPR_PAD
    src_off, ar = kc.SRC_OFF, kc.ar
    addr_ids = kc.addr_ids
    senders = G - RESERVE_CTAS
    if (bid == fx.Int32(1)) & (n_routes >= fx.Int32(RESERVE_MIN_ROUTES)):
        cnt = ar + fx.Int32(E * 4)
        base = cnt + fx.Int32(E * 4)
        runs = base + fx.Int32(E * 4)
        ids = create_buffer_resource_from_addr(
            addr_ids, num_records_bytes=n_routes * fx.Int32(4)
        )
        for j in range_constexpr((E + 127) // 128):
            comm_ops.store_i32_lds(
                fx.Int64(cnt + (tid + fx.Int32(128 * j)) * fx.Int32(4)), 0
            )
        _rawbar()

        # Count, keeping (expert, index in its run) of every route in LDS. A
        # load that is only partly in range reads zeros as a whole, so the
        # last quad moves back onto the last four ids and skips the ones the
        # quad before it counted.
        for first in range(tid * fx.Int32(4), n_routes, 2048):
            quads = []
            for j in range_constexpr(4):
                lo = first + fx.Int32(512 * j)
                last = n_routes - fx.Int32(4)
                at = fx.Int32((lo < last).select(lo, last))
                quads.append(
                    (lo, at, fx.Vector(buffer_load(ids, at, vec_width=4, dtype=T.i32)))
                )
            for j in range_constexpr(4):
                lo, at, quad = quads[j]
                for i in range_constexpr(4):
                    r = at + fx.Int32(i)
                    mine = (lo < n_routes) & (r >= lo)
                    v = fx.Int32(quad[i])
                    live = mine & (v >= fx.Int32(0)) & (v < fx.Int32(E))
                    e = fx.Int32(live.select(v, fx.Int32(0)))
                    live = live & _is_hot(kc, e, n_routes)
                    nth = fx.Int32(
                        comm_ops.atomic_add_lds(
                            fx.Int64(cnt + e * fx.Int32(4)),
                            fx.Int32(live.select(fx.Int32(1), fx.Int32(0))),
                        )
                    )
                    if mine:
                        comm_ops.store_i32_lds(
                            fx.Int64(runs + r * fx.Int32(4)), (e << fx.Int32(16)) | nth
                        )
        _rawbar()
        remote = create_buffer_resource_from_addr(
            peer_va(wave, off_ctl), num_records_bytes=src_off
        )
        pending = []
        for j in range_constexpr(EPR // WAVE):
            le = lane + fx.Int32(WAVE * j)
            e = wave * fx.Int32(EPR) + le
            n = fx.Int32(comm_ops.load_i32_lds(fx.Int64(cnt + e * fx.Int32(4))))
            addr = (par * fx.Int32(pad) + le) * fx.Int32(RUN_STRIDE * 4)
            pending.append(
                _buffer_atomic_add_ret(
                    remote,
                    fx.Int32((n != fx.Int32(0)).select(addr, fx.Int32(_OOB))),
                    n,
                    SCOPE_SYS,
                )
            )
        for j in range_constexpr(EPR // WAVE):
            e = wave * fx.Int32(EPR) + lane + fx.Int32(WAVE * j)
            comm_ops.store_i32_lds(fx.Int64(base + e * fx.Int32(4)), pending[j])
        _rawbar()
        # Routes r .. r + 3 are the four waves of one CTA.
        for r in range(tid * fx.Int32(4), n_routes, 512):
            offs = []
            for i in range_constexpr(4):
                q = r + fx.Int32(i)
                q = fx.Int32((q < n_routes).select(q, r))
                v = fx.Int32(comm_ops.load_i32_lds(fx.Int64(runs + q * fx.Int32(4))))
                b = fx.Int32(
                    comm_ops.load_i32_lds(
                        fx.Int64(base + (v >> fx.Int32(16)) * fx.Int32(4))
                    )
                )
                offs.append(b + (v & fx.Int32(0xFFFF)))
            c = r >> fx.Int32(2)
            rnd = c // fx.Int32(senders)
            c = c - rnd * fx.Int32(senders) + fx.Int32(RESERVE_CTAS)
            buffer_store(
                fx.Vector.from_elements(offs, dtype=fx.Int32),
                ctl,
                fx.Int32(gate + 4) + c * fx.Int32(GATE_STRIDE) + rnd * fx.Int32(4),
                cache_modifier=SCOPE_DEV,
            )
        rocdl.s_wait_storecnt(0)
        _rawbar()
        for j in range_constexpr(G // 128):
            buffer_store(
                gen,
                ctl,
                fx.Int32(gate) + (tid + fx.Int32(128 * j)) * fx.Int32(GATE_STRIDE),
                cache_modifier=SCOPE_DEV,
            )
        rocdl.s_wait_storecnt(0)
        _rawbar()


@device_fn
def reserve_batches(kc, n_routes):
    """One CTA per 512 routes reserves one run per nonempty expert.

    Each route has one producer and one consuming wave. Slots never opens
    the compact send gates, so use them as zero-initialized mailboxes.
    A very uneven source exceeding that space uses direct atomics instead.
    """
    ar, bid, tid, wave, lane = kc.ar, kc.bid, kc.tid, kc.wave, kc.lane
    npes, epr, experts = kc.npes, kc.EPR, kc.E
    peer_va, par, ctl = kc.peer_va, kc.par, kc.rsrc_ctl
    first = bid * fx.Int32(512)
    if (first < n_routes) & (n_routes <= fx.Int32(kc.G * GATE_STRIDE)):
        bases = ar + fx.Int32(experts * 4)
        for j in range_constexpr((experts + 127) // 128):
            comm_ops.store_i32_lds(
                fx.Int64(ar + (tid + fx.Int32(128 * j)) * fx.Int32(4)), 0
            )
        _rawbar()
        positions = []
        for j in range_constexpr(4):
            r = first + tid + fx.Int32(j * 128)
            # The ordinary ids descriptor spans 4 GiB, so a masked
            # 0x7fffffff load is not necessarily out of bounds.
            idx = fx.Int32((r < n_routes).select(r, fx.Int32(0)))
            v = fx.Int32(buffer_load(kc.rsrc_ids, idx, vec_width=1, dtype=T.i32))
            live = (r < n_routes) & (v >= fx.Int32(0)) & (v < fx.Int32(experts))
            e = fx.Int32(live.select(v, fx.Int32(0)))
            local = fx.Int32(
                comm_ops.atomic_add_lds(
                    fx.Int64(ar + e * fx.Int32(4)),
                    fx.Int32(live.select(fx.Int32(1), fx.Int32(0))),
                )
            )
            positions.append((e, local))
        _rawbar()
        # Each wave owns a destination at EP4, half a destination at
        # EP2, or two at EP8. Mask the padded lanes of 24/48-expert ranks.
        pending = []
        for d in range_constexpr((npes + 3) // 4):
            dst = wave // fx.Int32(4 // min(npes, 4)) + fx.Int32(d * 4)
            remote = create_buffer_resource_from_addr(
                peer_va(dst, kc.off_ctl), num_records_bytes=kc.SRC_OFF
            )
            for j in range_constexpr(((96 if npes == 2 else epr) + 31) // 32):
                le = lane + fx.Int32(j * 32)
                if const_expr(npes == 2):
                    le = le + (wave & fx.Int32(1)) * fx.Int32(96)
                e = dst * fx.Int32(epr) + le
                valid = le < fx.Int32(epr)
                safe = fx.Int32(valid.select(e, fx.Int32(0)))
                n = fx.Int32(comm_ops.load_i32_lds(fx.Int64(ar + safe * fx.Int32(4))))
                addr = (par * fx.Int32(kc.EPR_PAD) + le) * fx.Int32(RUN_STRIDE * 4)
                old = _buffer_atomic_add_ret(
                    remote,
                    fx.Int32((valid & (n != fx.Int32(0))).select(addr, fx.Int32(_OOB))),
                    n,
                    SCOPE_SYS,
                )
                pending.append((e, old, valid))
        for j in range_constexpr(len(pending)):
            e, old, valid = pending[j]
            if valid:
                comm_ops.store_i32_lds(fx.Int64(bases + e * fx.Int32(4)), old)
        _rawbar()
        # Every reservation has returned. Count once per batch so the
        # destination can plan while the payload waves are still working.
        if wave == fx.Int32(0):
            left = n_routes - first
            count = fx.Int32((left < fx.Int32(512)).select(left, fx.Int32(512)))
            signal_reserved(kc, count, n_routes)
        for j in range_constexpr(4):
            e, local = positions[j]
            base = fx.Int32(comm_ops.load_i32_lds(fx.Int64(bases + e * fx.Int32(4))))
            r = first + tid + fx.Int32(j * 128)
            buffer_store(
                base + local + fx.Int32(1),
                ctl,
                fx.Int32(kc.GATE_S) + r,
                mask=r < n_routes,
                cache_modifier=SCOPE_DEV,
            )


@device_fn
def batch_offset(kc, r):
    ctl, lane = kc.rsrc_ctl, kc.lane
    spin_end, alive, spin_fail = kc.spin_end, kc.alive, kc.spin_fail
    word = fx.Int32(kc.GATE_S) + r
    off = _uniform(_load_i32_dev(ctl, word))
    end = spin_end()
    live = fx.Int32(1)
    while (off == fx.Int32(0)) & (live != fx.Int32(0)):
        fx.rocdl.s_sleep(GATE_SLEEP)
        off = _uniform(_load_i32_dev(ctl, word))
        live = alive(end)
    if off == fx.Int32(0):
        spin_fail(1)
    # publish_produced drains this store before the step can close. No
    # generation tag can alias a route dormant across a counter wrap.
    buffer_store(
        fx.Int32(0), ctl, word, mask=lane == fx.Int32(0), cache_modifier=SCOPE_DEV
    )
    return off - fx.Int32(1)


def _reserve_one(kc, dst, le, live0):
    remote = create_buffer_resource_from_addr(
        kc.peer_va(dst, kc.off_ctl), num_records_bytes=kc.SRC_OFF
    )
    addr = (kc.par * fx.Int32(kc.EPR_PAD) + le) * fx.Int32(RUN_STRIDE * 4)
    return _buffer_atomic_add_ret(
        remote, fx.Int32(live0.select(addr, fx.Int32(_OOB))), 1, SCOPE_SYS
    )


@device_fn
def produce(kc, n_mine):
    """1. DISPATCH; returns (routes this wave produced, this rank's routes)."""
    CAP, DEST_STRIDE, E, EPR = kc.CAP, kc.DEST_STRIDE, kc.E, kc.EPR
    G, H, K, NG = kc.G, kc.H, kc.K, kc.NG
    NGL = kc.NGL
    PAYLOAD, ROW = kc.PAYLOAD, kc.ROW
    addr_ctl, lane = kc.addr_ctl, kc.lane

    # A lane quantizes NG 32-column groups; with hidden % 1024 the last slab
    # holds NGL < WAVE groups. Its idle lanes reread a group of the previous
    # slab (in the row, never past it) and store nothing.
    PART = NGL < WAVE

    def _grp(jj):
        g = lane + fx.Int32(jj * WAVE)
        if const_expr(PART and jj == NG - 1):
            g = fx.Int32((lane < fx.Int32(NGL)).select(g, g - fx.Int32(WAVE)))
        return g

    def _pmask(jj):
        if const_expr(PART and jj == NG - 1):
            return {"mask": lane < fx.Int32(NGL)}
        return {}

    def _slanes(jj):
        return NGL // 4 if (PART and jj == NG - 1) else 8

    off_disp, off_rowmap = kc.off_disp, kc.off_rowmap
    peer_va, rank, rsrc_ids, rsrc_wts = kc.peer_va, kc.rank, kc.rsrc_ids, kc.rsrc_wts
    rsrc_x, tok = kc.rsrc_x, kc.tok
    wave_gid = kc.wave_gid
    # One wave per route (t, k): the token's quant is redone per route
    # (cheap next to the remote round trip) so the routes go out in
    # parallel. Its lane 0 reserves the destination slot first; the
    # atomic is in flight across the quant.
    n_routes = tok * fx.Int32(K)
    if const_expr(kc.GROUP_RESERVE):
        # The lead and histogram CTAs have no payload work. Every other
        # active wave owns at most one route and waits only after quant.
        wave_gid = fx.Int32(
            (wave_gid >= fx.Int32(8)).select(wave_gid - fx.Int32(8), n_routes)
        )

    stride = G * 4
    if const_expr(kc.RUN_RESERVE):
        # A step below RESERVE_MIN_ROUTES < stride has one round: every wave
        # keeps its own route.
        lead = RESERVE_CTAS * 4
        stride = (G - RESERVE_CTAS) * 4
        reserves = n_routes >= fx.Int32(RESERVE_MIN_ROUTES)
        shifted = fx.Int32(
            (wave_gid >= fx.Int32(lead)).select(wave_gid - fx.Int32(lead), n_routes)
        )
        wave_gid = fx.Int32(reserves.select(shifted, wave_gid))

    def load_token(t):
        # The row depends only on the token, not the route id: loads retire in
        # issue order, so behind the remote round trip the quant could
        # not start until the atomic returned.
        raws = []
        for jj in range_constexpr(NG):
            in_dw = t * fx.Int32(H // 2) + _grp(jj) * fx.Int32(16)
            for c in range_constexpr(4):
                raws.append(
                    buffer_load(
                        rsrc_x,
                        in_dw + fx.Int32(4 * c),
                        vec_width=4,
                        dtype=T.i32,
                    )
                )
        return raws

    for r in range(wave_gid, n_routes, stride):
        n_mine = n_mine + fx.Int32(1)
        t = r // fx.Int32(K)
        if const_expr(kc.PEER_CLOSE):
            raws = load_token(t)
        gid = fx.Int32(
            buffer_load(rsrc_ids, r, vec_width=1, dtype=T.i32, is_scalar=True)
        )
        w_bits = route_weight_bits(
            buffer_load(rsrc_wts, r, vec_width=1, dtype=T.i32, is_scalar=True)
        )
        valid = (gid >= fx.Int32(0)) & (gid < fx.Int32(E))
        gid_s = fx.Int32(valid.select(gid, fx.Int32(0)))
        dst = gid_s // fx.Int32(EPR)
        le = gid_s - dst * fx.Int32(EPR)
        live0 = valid & (lane == fx.Int32(0))
        if const_expr(not kc.PEER_CLOSE):
            raws = load_token(t)
        if const_expr(kc.RUN_RESERVE):
            hot = fx.Int32(
                _is_hot(kc, gid_s, n_routes).select(fx.Int32(1), fx.Int32(0))
            )
            hot = valid & reserves & (_uniform(hot) != fx.Int32(0))
            live0 = live0 & ~hot
        if const_expr(kc.BATCH_RESERVE):
            off_l = fx.Int32(0)
            if n_routes > fx.Int32(G * GATE_STRIDE):
                off_l = _reserve_one(kc, dst, le, live0)
        elif const_expr(not kc.GROUP_RESERVE):
            off_l = _reserve_one(kc, dst, le, live0)
        # Lane l owns 32-column groups l + 32 * jj: 64 B of bf16 in,
        # 16 B of fp4 and one e8m0 byte out (compact_plan._wire_quant).
        packed = []
        scales = []
        for jj in range_constexpr(NG):
            amax = fx.Float32(AMAX_FLOOR)
            chunks = []
            for c in range_constexpr(4):
                bf = fx.Vector(raws[4 * jj + c]).bitcast(fx.BFloat16)
                chunks.append(bf)
                f32x8 = bf.to(fx.Float32)
                for e_ in range_constexpr(8):
                    amax = fx.max(amax, abs(f32x8[e_]))
            e8m0 = emit_mx_e8m0_scale(amax, mode=_MX_ROUND_UP, dtype=_MxDtype.FP4_E2M1)
            scale_f32 = (fx.Int32(e8m0) << fx.Int32(23)).bitcast(fx.Float32)
            for c in range_constexpr(4):
                packed.append(
                    fx.Int32(
                        emit_cvt_scalef32_pk8_fp4_bf16(
                            chunks[c], scale_f32, i32_ty=T.i32
                        )
                    )
                )
            scales.append(fx.Int32(e8m0) & fx.Int32(0xFF))
        packed_v = []
        for jj in range_constexpr(NG):
            packed_v.append(
                fx.Vector.from_elements(packed[4 * jj : 4 * jj + 4], dtype=fx.Int32)
            )
        # Lane q < 8 packs the e8m0 bytes of groups 4q .. 4q+3 of each
        # 32-group slab into one dword.
        sc_dw = []
        for jj in range_constexpr(NG):
            w_ = fx.Int32(0)
            for b in range_constexpr(4):
                src = ((lane & fx.Int32(7)) * fx.Int32(4) + fx.Int32(b)) * fx.Int32(4)
                w_ = w_ | (
                    fx.Int32(ds_bpermute(T.i32, src, scales[jj])) << fx.Int32(8 * b)
                )
            sc_dw.append(w_)
        if const_expr(kc.GROUP_RESERVE):
            wait_gate = kc.wait_gate
            wait_gate(kc.GATE_S, GATE_STRIDE, 1)
            off_l = _load_i32_dev(
                kc.rsrc_ctl, fx.Int32(kc.GATE_S + 256 * GATE_STRIDE) + r
            )
        if const_expr(kc.RUN_RESERVE):
            wait_gate = kc.wait_gate
            if hot:
                wait_gate(kc.GATE_S, GATE_STRIDE, 1)
                off_l = _load_i32_dev(
                    kc.rsrc_ctl,
                    fx.Int32(kc.GATE_S + 4)
                    + kc.bid * fx.Int32(GATE_STRIDE)
                    + r // fx.Int32(stride) * fx.Int32(4)
                    + kc.wave,
                )
        off = _uniform(readlane(T.i32, arith.unwrap(off_l), 0))
        if const_expr(kc.BATCH_RESERVE):  # noqa: SIM102 - preserve DSL staging
            if n_routes <= fx.Int32(G * GATE_STRIDE):
                off = batch_offset(kc, r)
        if valid & (off < fx.Int32(CAP)):
            row = le * fx.Int32(CAP) + off
            # Sized resources: a masked buffer store sends its idle
            # lanes to offset 0x7FFFFFFF, which must be OOB.
            rsrc_row = create_buffer_resource_from_addr(
                peer_va(dst, off_disp) + fx.Int64(row) * fx.Int64(ROW),
                num_records_bytes=ROW,
            )
            for jj in range_constexpr(NG):
                buffer_store(
                    packed_v[jj],
                    rsrc_row,
                    (lane + fx.Int32(jj * WAVE)) * fx.Int32(4),
                    **_pmask(jj),
                    cache_modifier=SCOPE_SYS,
                )
            for jj in range_constexpr(NG):
                buffer_store(
                    sc_dw[jj],
                    rsrc_row,
                    fx.Int32(PAYLOAD // 4 + jj * 8) + lane,
                    mask=lane < fx.Int32(_slanes(jj)),
                    cache_modifier=SCOPE_SYS,
                )
            rsrc_rm = create_buffer_resource_from_addr(
                peer_va(dst, off_rowmap) + fx.Int64(row) * fx.Int64(8),
                num_records_bytes=8,
            )
            meta = fx.Int32(rank * DEST_STRIDE) + r
            buffer_store(
                fx.Vector.from_elements([meta, w_bits], dtype=fx.Int32),
                rsrc_rm,
                fx.Int32(0),
                mask=lane == fx.Int32(0),
                cache_modifier=SCOPE_SYS,
            )
        if valid & (off >= fx.Int32(CAP)) & (lane == fx.Int32(0)):
            comm_ops.atomic_add_agent(addr_ctl + fx.Int64(CTL_ERR * 4), fx.Int32(1))
    return n_mine, n_routes


@device_fn
def signal_reserved(kc, n_mine, n_routes):
    """EARLY: tell every destination its counters from this rank are final."""
    RS_OFF, addr_ctl, bid, gen, lane = kc.RS_OFF, kc.addr_ctl, kc.bid, kc.gen, kc.lane
    npes, off_ctl, par, peer_va, rank = kc.npes, kc.off_ctl, kc.par, kc.peer_va, kc.rank
    wave = kc.wave
    # Every slot atomic of this wave has returned (its rows used
    # the offsets), so the peers' counters hold this wave's routes:
    # the wave completing the count tells every destination its
    # counters from this rank are final, before any row retires.
    res_before = fx.Int32(0)
    if (n_mine > fx.Int32(0)) & (lane == fx.Int32(0)):
        res_before = fx.Int32(
            comm_ops.atomic_add_agent(
                addr_ctl + fx.Int64(CTL_TALLY * 4) + fx.Int64(par) * 128,
                n_mine,
            )
        )
    res_before = _uniform(readlane(T.i32, arith.unwrap(res_before), 0))
    res_last = (n_mine > fx.Int32(0)) & (res_before + n_mine == n_routes)
    res_last = res_last | (
        (n_routes == fx.Int32(0)) & (bid == fx.Int32(0)) & (wave == fx.Int32(0))
    )
    if res_last & (lane < fx.Int32(npes)):
        comm_ops.store_i32_global_system_monotonic(
            peer_va(lane, off_ctl) + fx.Int64(RS_OFF + rank * FLAG_STRIDE),
            gen,
        )


def _warm_expert(ids, rank, n_routes, lane, rounds, ordinal):
    """Select the ordinal-th distinct local destination of this source, or 96.

    This is a lower bound on the active set, not a plan: other sources and
    multi-tile experts can change when a weight is used, never its address.
    """
    # Top-6 gives whole pairs. Redirect a short final round to the first
    # live pair; duplicate ids make no difference to a presence bitmap.
    pairs = []
    for j in range(rounds):
        r = lane * fx.Int32(2) + fx.Int32(j * 64)
        idx = fx.Int32((r + fx.Int32(1) < n_routes).select(r, fx.Int32(0)))
        pairs.append(fx.Vector(buffer_load(ids, idx, vec_width=2, dtype=T.i32)))
    masks = [fx.Int32(0) for _ in range(3)]
    for pair in pairs:
        for i in range(2):
            gid = fx.Int32(pair[i])
            bit = fx.Int32(1) << (gid & fx.Int32(31))
            # Only groups 0..11 can match: negative and >=384 ids drop out.
            for j in range(3):
                hit = (gid >> fx.Int32(5)) == fx.Int32(rank * 3 + j)
                masks[j] = masks[j] | fx.Int32(hit.select(bit, fx.Int32(0)))
    for shift in range(5):
        src = (lane ^ fx.Int32(1 << shift)) * fx.Int32(4)
        for j in range(3):
            masks[j] = masks[j] | fx.Int32(ds_bpermute(T.i32, src, masks[j]))
    # Popcount through lane l; the first prefix > ordinal owns the slice.
    expert, prior = fx.Int32(0), fx.Int32(0)
    for mask in masks:
        end = prior + _popc_i32(mask << (fx.Int32(31) - lane))
        expert = expert + _popc_i32(fx.Int32(ballot(T.i32, end <= ordinal)))
        prior = prior + _popc_i32(mask)
    return _uniform(expert)


def _warm_iod_slice(w1, sf, table, expert, col, owner, lane, stages, first_pair):
    """Use the native 512x128 step masks for both slot reader ratios.

    The phase row is the same one the placed GEMM reads. The two
    16 KiB owners need not have the same home bit.
    """
    word = (expert * fx.Int32(9) + col) * fx.Int32(4)
    phase = fx.Vector(buffer_load(table, word, vec_width=4, dtype=T.i32))
    left, right, sbits, origins = [_uniform(fx.Int32(phase[i])) for i in range(4)]
    bbits = fx.Int32((owner == fx.Int32(0)).select(left, right))
    bbase, sbase = origins & fx.Int32(65535), origins >> fx.Int32(16)
    for p in range(stages // 2):
        pair = first_pair + fx.Int32(p)
        bbit = (bbits >> pair) & fx.Int32(1)
        sbit = (sbits >> pair) & fx.Int32(1)
        # Two K128 steps share the scale granule. Lanes 0:16 read
        # the first step, 16:32 the second, one dword per cache line.
        stage = sbase + pair * fx.Int32(2)
        scale = (
            (stage >> fx.Int32(3)) * fx.Int32(8192)
            + sbit * fx.Int32(4096)
            + (stage & fx.Int32(7)) * fx.Int32(512)
            + owner * fx.Int32(256)
            + (lane >> fx.Int32(4)) * fx.Int32(512)
            + (lane & fx.Int32(15)) * fx.Int32(16)
        )
        reads = [fx.Int32(buffer_load(sf, scale, vec_width=1, dtype=T.i32))]
        unit = bbase + pair * fx.Int32(4) + owner * fx.Int32(2)
        for k in range(2):
            idx = (unit + fx.Int32(k)) * fx.Int32(2) + bbit
            base = idx * fx.Int32(16384 // 4) + lane * fx.Int32(16)
            for j in range(8):
                off = base + fx.Int32(j * WAVE * 16)
                reads.append(fx.Int32(buffer_load(w1, off, vec_width=1, dtype=T.i32)))
        # FlyDSL has no keep-alive for speculative cache reads.
        _llvm.InlineAsmOp(
            res=None,
            operands_=[arith.unwrap(v) for v in reads],
            asm_string="",
            constraints=",".join(["v"] * len(reads)),
            has_side_effects=True,
            is_align_stack=False,
        )


@device_fn
def prefetch_iod_w1(kc, n_routes, stages):
    """Only idle waves on CTAs 224..511; the last payload CTA is 193."""
    bid, wave, lane = kc.bid, kc.wave, kc.lane
    first = kc.G - 16 * 18
    if (bid >= fx.Int32(first)) & (wave >= fx.Int32(2)) & (n_routes >= fx.Int32(2)):
        xr = (bid + _uniform(launch_rotation())) & fx.Int32(7)
        dom = xr >> fx.Int32(2)
        ticket = ((bid - fx.Int32(first)) >> fx.Int32(3)) * fx.Int32(4) + (
            xr & fx.Int32(3)
        )
        ordinal = ticket // fx.Int32(9)
        slot = ticket - ordinal * fx.Int32(9)
        ids = create_buffer_resource_from_addr(
            kc.addr_ids, num_records_bytes=kc.DEST_STRIDE * 4
        )
        expert = _warm_expert(
            ids, kc.rank, n_routes, lane, (kc.DEST_STRIDE + 63) // 64, ordinal
        )
        # Four regular columns per domain, two CTAs per column. The
        # ninth N512 is paired across experts; only its home IOD issues.
        if (expert < fx.Int32(kc.EPR)) & (
            (slot != fx.Int32(8)) | ((expert & fx.Int32(1)) == dom)
        ):
            regular = fx.Int32(1) - (slot >> fx.Int32(3))
            col = (
                (slot & fx.Int32(-4))
                + ((slot >> fx.Int32(1)) & fx.Int32(1))
                + regular * dom * fx.Int32(2)
            )
            first_pair = (slot & fx.Int32(1)) * fx.Int32(stages // 2)
            table = create_buffer_resource_from_addr(
                kc.phase1, num_records_bytes=kc.EPR * 9 * 16
            )
            w1 = create_buffer_resource_from_addr(
                fx.Int64(fx.ptrtoint(kc.arg_w1)),
                num_records_bytes=kc.EPR * kc.N1 * kc.H // 2,
            )
            sf = create_buffer_resource_from_addr(
                fx.Int64(fx.ptrtoint(kc.arg_w1_scale)),
                num_records_bytes=kc.EPR * kc.N1 * kc.H // 32,
            )
            _warm_iod_slice(
                w1, sf, table, expert, col, wave - fx.Int32(2), lane, stages, first_pair
            )


@device_fn
def prefetch_w1(kc):
    """Read the W1 slice this CTA's first item most likely needs."""
    EPR, H, N1, NT1, PREF_B = kc.EPR, kc.H, kc.N1, kc.NT1, kc.PREF_B
    addr_ctl, arg_w1, bid, i32_rows = kc.addr_ctl, kc.arg_w1, kc.bid, kc.i32_rows
    tid, tile_n, tok = kc.tid, kc.tile_n, kc.tok
    pref = bid != fx.Int32(0)
    if const_expr(kc.SE):
        # The shared items (megakernel.shared) ran until the plan was out,
        # or this CTA takes no static item: nothing to read ahead for.
        pref = pref & (kc.sh_planned == fx.Int32(0))
    # While the plan is pending HBM is idle: read the W1 slice this
    # CTA's first item most likely needs (m-tile bid // NT1 is
    # expert bid // NT1 when every expert before it has rows), so
    # that item finds it in cache. Real loads, PREF_DEPTH x 16 B in
    # flight per lane, folded into one word that is stored only on
    # an impossible value (global_prefetch hints measured no gain).
    e_p = bid // fx.Int32(NT1)
    n_p = bid - e_p * fx.Int32(NT1)
    if pref & (tok >= fx.Int32(kc.PREF_MIN_TOK)) & (e_p < fx.Int32(EPR)):
        w1_base = fx.Int64(fx.ptrtoint(fx.recast_iter(fx.Int8, arg_w1)))
        rsrc_w1p = create_buffer_resource_from_addr(
            w1_base
            + fx.Int64(e_p * fx.Int32(N1) + n_p * fx.Int32(tile_n)) * fx.Int64(H // 2)
        )
        acc_p = fx.Int32(0)
        for p_off in range(tid * fx.Int32(16), PREF_B, 4 * WAVE * 16 * PREF_DEPTH):
            vs = [
                fx.Vector(
                    buffer_load(
                        rsrc_w1p,
                        (p_off + fx.Int32(q * 4 * WAVE * 16)) // fx.Int32(4),
                        vec_width=4,
                        dtype=T.i32,
                    )
                )
                for q in range_constexpr(PREF_DEPTH)
            ]
            for v4 in vs:
                acc_p = acc_p ^ fx.Int32(v4[0])
        if acc_p == i32_rows + fx.Int32(0x5A5A5A5A):
            comm_ops.atomic_add_agent(addr_ctl + fx.Int64(CTL_ERR * 4), fx.Int32(0))
