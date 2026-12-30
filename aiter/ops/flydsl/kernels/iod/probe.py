# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""IOD phase probe (gfx1250, SPX + NPS1): the homes of listed 2 MiB pages.

home(addr) = a14 ^ a17 ^ a20 ^ phase[addr >> 21]; workgroup b runs on domain
((b + c) % 8) >= 4, c the launch's rotation (``device.launch_rotation``). One
launch of 8 probers, one per workgroup class, all running: prober b walks the
listed pages and times one cold load in each of 16 granules of the page's
first 256 KiB, whose home bits a14 ^ a17 alternate, so the faster parity names
domain(b) ^ phase(page) without an absolute latency threshold. Eight concurrent
single loads do not contend.

A launch whose other workgroups exit at once does not keep that mapping, so
every prober has to run. A pass is kept only if the relative pattern of the
eight classes names the rotation every prober's ``launch_rotation`` reads;
the others are relaunched on another stream. Each class must agree on
(nearly) every page of the kept passes, else the probe reports no phase.

Lines left dirty in the memory-side cache blur the two parities until they
are written back, and reading drains them, so the probe first streams
``EVICT_BYTES`` of reads.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import numpy as np
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T

from ..tensor_shim import (
    _run_compiled,
    buf_copy_load,
    buf_copy_store,
    ptr_arg,
    ptr_buf_tensor,
)
from .device import launch_rotation

PAGE = 2 << 20
PROBERS = 8
NGRAN = 16
#: A class agreeing with the others on fewer pages than this fails the probe.
MIN_CLASS_AGREE = 0.9
#: Fraction of measurements that must strictly favor an individual page's phase.
MIN_PAGE_AGREE = 0.9
#: Launches in all, warm-up included: each reads its own cold 128 B line of a granule.
MAX_LAUNCHES = 128 // PROBERS
_PAR = np.array([(g ^ (g >> 3)) & 1 for g in range(NGRAN)])
_ROT = np.array(
    [[((b + c) & 7) >= 4 for b in range(PROBERS)] for c in range(8)], dtype=np.int64
)
#: Reads streamed before probing; 256 MiB was the least that drained a
#: freshly written tensor on gfx1250.
EVICT_BYTES = 512 << 20


def _timed_load(addr):
    """Realtime ticks around one global load at ``addr`` (i64), waited in place."""
    # Raw: the pinned FlyDSL has no realtime-counter read, and only one asm block
    # keeps the load and both waits between the two reads.
    res = ir.Type.parse("!llvm.struct<(i64, i64, i32)>")
    r = _llvm.inline_asm(
        res,
        [addr.ir_value()],
        "s_sendmsg_rtn_b64 $0, sendmsg(MSG_RTN_GET_REALTIME)\n"
        "s_wait_kmcnt 0\n"
        "global_load_b32 $2, $3, off\n"
        "s_wait_loadcnt 0\n"
        "s_sendmsg_rtn_b64 $1, sendmsg(MSG_RTN_GET_REALTIME)\n"
        "s_wait_kmcnt 0",
        "=&s,=&s,=&v,v",
        has_side_effects=True,
    )
    t0 = fx.Int64(_llvm.extractvalue(T.i64, r, [0]))
    t1 = fx.Int64(_llvm.extractvalue(T.i64, r, [1]))
    return (t1 - t0).to(fx.Int32)


@flyc.jit
def _launch_probe(
    base: fx.Int64,
    lat: fx.Pointer,
    pages: fx.Pointer,
    npg: fx.Int32,
    line: fx.Int32,
    stream: fx.Stream,
):
    # The cache key follows only this body's globals, not the kernel's below.
    _ = launch_rotation

    @flyc.kernel(name="iod_loc_probe_pages", known_block_size=[32, 1, 1])
    def kernel(
        base: fx.Int64,
        lat: fx.Pointer,
        pages: fx.Pointer,
        npg: fx.Int32,
        line: fx.Int32,
    ):
        bid = fx.block_idx.x
        tid = fx.thread_idx.x
        if tid == 0:
            out = ptr_buf_tensor(lat, fx.Int32)
            pg = ptr_buf_tensor(pages, fx.Int32)
            # A 128 B line per (pass, prober): cold, and never shared.
            slot = (line * PROBERS + bid) & 127
            lo = fx.Int64(slot) * 128
            for p in range(fx.Int32(0), npg, fx.Int32(1)):
                page = base + (fx.Int64(buf_copy_load(pg, p)) << 21) + lo
                for g in range_constexpr(NGRAN):
                    t = _timed_load(page + g * 16384)
                    buf_copy_store(out, (bid * npg + p) * NGRAN + g, t)
            buf_copy_store(out, PROBERS * NGRAN * npg + bid, launch_rotation())

    kernel(base, lat, pages, npg, line).launch(
        grid=(PROBERS, 1, 1), block=(32, 1, 1), stream=stream
    )


def _rotation(odd_fast: np.ndarray):
    """Rotation c in 0..3 of one launch (c and c + 4 read the same), or None.

    Class b's odd-fast pages are domain(b) ^ phase; relative to class 0 the
    phase cancels and leaves domain(b) ^ domain(0), which names the rotation.
    """
    rel = (odd_fast != odd_fast[:1]).mean(1)
    if np.minimum(rel, 1 - rel).max() > 1 - MIN_CLASS_AGREE:
        return None
    rel = (rel > 0.5).astype(np.int64)
    for c in range(4):
        if np.array_equal(_ROT[c] ^ _ROT[c][0], rel):
            return c
    return None


def _drain_dirty_lines(dev):
    try:
        junk = torch.empty(EVICT_BYTES // 4, dtype=torch.int32, device=dev)
    except torch.OutOfMemoryError:
        return
    junk.sum(dtype=torch.int64)


def probe_pages(
    base: int, pages, device, npass: int = 4, *, return_validity: bool = False
):
    """Phase u8[len(pages)] of the 2 MiB pages ``base + p * PAGE``, p in
    ``pages``, or None when a workgroup class does not follow the domain
    formula or fewer than ``npass`` launches after the warm-up run at the
    rotation ``launch_rotation`` reads. ``base`` is 2 MiB aligned and each
    listed page's first 256 KiB is readable.

    With ``return_validity``, success returns ``(phase, valid)``. A page is
    valid if the fraction of kept measurements strictly favoring the winning
    phase reaches ``MIN_PAGE_AGREE``. Tied medians support neither phase.
    """
    npg = len(pages)
    assert base % PAGE == 0 and npg > 0 and npass + 1 <= MAX_LAUNCHES
    dev = torch.device(device)
    pg = torch.as_tensor(np.asarray(pages, dtype=np.int32), device=dev)
    lat = torch.zeros(PROBERS * npg * NGRAN + PROBERS, dtype=torch.int32, device=dev)
    current = torch.cuda.current_stream(dev)
    _drain_dirty_lines(dev)
    stream = current
    est = []
    untied = []
    # Launch 0 is a discarded warm-up: the first loads after an idle GPU read
    # slow on either domain.
    for line in range(MAX_LAUNCHES):
        stream.wait_stream(current)
        _run_compiled(
            _launch_probe,
            base,
            ptr_arg(lat),
            ptr_arg(pg),
            npg,
            line,
            fx.Stream(stream),
            specialization_key=("device", dev.index),
        )
        current.wait_stream(stream)
        h = lat.cpu().numpy()
        t = h[: PROBERS * npg * NGRAN].reshape(PROBERS, npg, NGRAN)
        odd = np.median(t[:, :, _PAR == 1], 2)
        even = np.median(t[:, :, _PAR == 0], 2)
        odd_fast = odd < even
        c = int(h[-PROBERS])
        if _rotation(odd_fast) != c & 3 or (h[-PROBERS:] != c).any():
            # Another stream is the only handle on which pipe the next launch takes.
            stream = torch.cuda.Stream(dev)
            continue
        if line == 0:
            continue
        # Odd granules are homed on 1 ^ phase: fast iff that is the prober's domain.
        est.append(_ROT[c][:, None] ^ odd_fast.astype(np.int64))
        if return_validity:
            untied.append(odd != even)
        if len(est) == npass:
            break
    if len(est) < npass:
        return None
    est = np.stack(est)
    votes = est.sum((0, 1))
    phase = (2 * votes > npass * PROBERS).astype(np.uint8)
    agree = est == phase[None, None, :]
    if agree.mean((0, 2)).min() < MIN_CLASS_AGREE:
        return None
    if return_validity:
        # A reliable class across the pool can still misread one page.
        valid = (agree & np.stack(untied)).mean((0, 1)) >= MIN_PAGE_AGREE
        return phase, valid
    return phase
