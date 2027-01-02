# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL kernels that put attention inputs and partial outputs to peer ranks with arrival
counters, over MORI SDMA (one host) or RDMA (GDA, across hosts).

Every put bumps the receiver's counter for (sender, queue). Queue q carries heads q, q + NQ, ...
in order, a fixed number of puts per head, so a consumer knows from the counter which heads have
landed. When NQ does not divide the head count, a queue without a head in the last round puts
the same number of PAD_BYTES copies to the receiver's pad region instead, so that every counter
advances by the same amount per call. The kernels for those consumers are the ARRIVAL_WAIT MHA
v4 code objects and lse_merge with a wait. The host classes are in
aiter/ops/flydsl/arrival_comm.py.
"""

import functools
import os
import zlib
from pathlib import Path

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.compiler.extern_link import link_extern
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.extern import ffi
from flydsl.expr.typing import T

from aiter.jit.core import get_user_jit_dir

_SHIM = Path(__file__).with_name("arrival_shim.cpp")
# The size of a padding put, and the least size of the pad region that it writes.
PAD_BYTES = 16


def rounds(H, NQ):
    """Heads per queue, counting the padding round."""
    return -(-H // NQ)


def _gptr(ty, addr, align):
    return fx.inttoptr(
        fx.PointerType.get(ty, fx.AddressSpace.Global, align), fx.Int64(addr)
    )


def _mori_headers_crc(include_dirs):
    """CRC of the MORI headers that the shim can include, so that a MORI upgrade rebuilds it."""
    crc = 0
    for root in include_dirs:
        tree = Path(root) / "mori"
        if tree.is_dir():
            for header in sorted(p for p in tree.rglob("*.h*") if p.is_file()):
                crc = zlib.crc32(header.read_bytes(), crc)
    return crc


@functools.cache
def shim_bitcode():
    """arrival_shim.cpp as bitcode, built with MORI's JIT flags for this host's NIC and cached
    in the aiter JIT directory, keyed on the source, the NIC defines and the MORI headers. One
    rank builds; the others wait for it."""
    from aiter.ops.communication import _mori_env

    with _mori_env():
        from mori.jit.config import detect_build_config, get_mori_source_root
        from mori.jit.core import (
            FileBaton,
            _collect_include_dirs,
            _hipcc_device_bc,
            _nic_defines,
            _strip_lifetime_intrinsics,
        )

    out_dir = Path(get_user_jit_dir()) / "build" / "arrival_shim"
    out_dir.mkdir(parents=True, exist_ok=True)
    include_dirs = _collect_include_dirs(get_mori_source_root())
    # The ccoDevComm layout that the signal lookups read depends on the NIC provider.
    key = zlib.crc32(
        _SHIM.read_bytes() + " ".join(_nic_defines()).encode(),
        _mori_headers_crc(include_dirs),
    )
    out = out_dir / f"arrival_shim_{key:08x}.bc"
    if out.is_file():
        return str(out)
    cfg = detect_build_config()
    with FileBaton(out_dir / ".lock", wait_for=str(out)) as baton:
        if baton.skipped or out.is_file():
            return str(out)
        raw = out.with_suffix(f".{os.getpid()}.raw.bc")
        _hipcc_device_bc(
            cfg,
            _SHIM,
            include_dirs,
            raw,
            cov=6,
            extra_defines=["-DBUILD_CCO_SDMA=1"],
        )
        _strip_lifetime_intrinsics(cfg, raw, out)
        raw.unlink(missing_ok=True)
    return str(out)


def _sdma_put():
    return link_extern(
        ffi(
            "ring_sdma_put_rsig",
            ["uint64", "int32", "uint64", "uint64", "uint64", "int32"],
            "int32",
        ),
        bitcode_path=shim_bitcode(),
    )


def build_kv_put_kernel(R, NQ, H, SL, D, esize):
    """K/V all-gather put. One lane per (peer, queue): queue q posts this rank's chunk of heads
    q, q + NQ, ..., K then V for each, into slot `rank + (rank < peer)` of the peer's
    [H, R * SL, D] K and V buffers. launch(dc, pbases, my_base, off_k, off_v, off_pad, rank).
    """
    put = _sdma_put()
    head_bytes = R * SL * D * esize
    chunk_bytes = SL * D * esize

    @flyc.kernel(
        name=f"arrival_kv_put_r{R}_q{NQ}_h{H}_s{SL}_d{D}_e{esize}",
        known_block_size=[64, 1, 1],
    )
    def put_kernel(
        dc: fx.Int64,
        pbases: fx.Int64,
        my_base: fx.Int64,
        off_k: fx.Int64,
        off_v: fx.Int64,
        off_pad: fx.Int64,
        rank: fx.Int32,
    ):
        lane = fx.Int32(gpu.thread_id("x"))
        if lane < fx.Int32((R - 1) * NQ):
            pi = lane // fx.Int32(NQ)
            q = lane % fx.Int32(NQ)
            peer = (rank + fx.Int32(1) + pi) % fx.Int32(R)
            slot = rank + fx.Int32(1) - (rank - peer + fx.Int32(R)) // fx.Int32(R)
            pb = fx.Int64(
                fx.generic_load(
                    _gptr(T.i64, pbases + fx.Int64(peer) * fx.Int64(8), 8),
                    dtype=fx.Int64,
                )
            )

            def put_head(h):
                src_off = fx.Int64(h) * fx.Int64(head_bytes)
                dst_off = src_off + fx.Int64(slot) * fx.Int64(chunk_bytes)
                for off in (off_k, off_v):
                    put(
                        dc,
                        peer,
                        pb + off + dst_off,
                        my_base + off + src_off,
                        fx.Int64(chunk_bytes),
                        q,
                    )

            for i in range_constexpr(rounds(H, NQ)):
                h = q + fx.Int32(i * NQ)
                if const_expr((i + 1) * NQ <= H):
                    put_head(h)
                else:
                    if h < fx.Int32(H):
                        put_head(h)
                    if h >= fx.Int32(H):
                        for _ in range_constexpr(2):
                            put(
                                dc,
                                peer,
                                pb + off_pad,
                                my_base + off_pad,
                                fx.Int64(PAD_BYTES),
                                q,
                            )

    @flyc.jit
    def launch(
        dc: fx.Int64,
        pbases: fx.Int64,
        my_base: fx.Int64,
        off_k: fx.Int64,
        off_v: fx.Int64,
        off_pad: fx.Int64,
        rank: fx.Int32,
        stream: fx.Stream,
    ):
        put_kernel(dc, pbases, my_base, off_k, off_v, off_pad, rank).launch(
            grid=(1, 1, 1), block=(64, 1, 1), stream=stream
        )

    return launch


def _peer_indices(rank, pi, R):
    """(peer, this rank's index among the peer's others, the peer's index among this rank's
    others) for the pi-th peer after this rank."""
    peer = (rank + fx.Int32(1) + pi) % fx.Int32(R)
    slot = rank - (rank - peer + fx.Int32(R)) // fx.Int32(R)
    idx = peer - (peer - rank + fx.Int32(R)) // fx.Int32(R)
    return peer, slot, idx


def _piece_offsets(piece, h, idx, slot):
    """(source, destination) offsets of one piece of head h; see build_sdma_head_put_kernel."""
    src_off, src_head, src_peer, dst_off, dst_head, dst_slot, _ = piece
    src = (
        fx.Int64(src_off) + h * fx.Int64(src_head) + fx.Int64(idx) * fx.Int64(src_peer)
    )
    dst = (
        fx.Int64(dst_off) + h * fx.Int64(dst_head) + fx.Int64(slot) * fx.Int64(dst_slot)
    )
    return src, dst


def _piece_or_pad(piece, h, H, idx, slot, pad_off):
    """(source, destination, bytes) of one piece of head h (a Python int), or of a padding put
    when h is past the last head."""
    if h < H:
        return (*_piece_offsets(piece, fx.Int64(h), idx, slot), piece[-1])
    return fx.Int64(pad_off), fx.Int64(pad_off), PAD_BYTES


def build_sdma_head_put_kernel(R, NQ, H, pieces, pad_off, name):
    """Head-major SDMA put to every peer. One lane per (peer, queue); queue q posts, for heads
    q, q + NQ, ... in order, every piece (src_off, src_head, src_peer, dst_off, dst_head,
    dst_slot, nbytes) of the head: from my_base + src_off + h * src_head + i * src_peer, where i
    indexes the peer among this rank's others, to the peer's base + dst_off + h * dst_head +
    s * dst_slot, where s indexes this rank among the peer's others. pad_off: the offset of the
    pad region in every arena. launch(dc, pbases, my_base, rank)."""
    put = _sdma_put()

    @flyc.kernel(name=name, known_block_size=[64, 1, 1])
    def put_kernel(dc: fx.Int64, pbases: fx.Int64, my_base: fx.Int64, rank: fx.Int32):
        lane = fx.Int32(gpu.thread_id("x"))
        if lane < fx.Int32((R - 1) * NQ):
            q = lane % fx.Int32(NQ)
            peer, slot, idx = _peer_indices(rank, lane // fx.Int32(NQ), R)
            pb = fx.Int64(
                fx.generic_load(
                    _gptr(T.i64, pbases + fx.Int64(peer) * fx.Int64(8), 8),
                    dtype=fx.Int64,
                )
            )

            def put_head(h):
                for piece in pieces:
                    src, dst = _piece_offsets(piece, h, idx, slot)
                    put(dc, peer, pb + dst, my_base + src, fx.Int64(piece[-1]), q)

            for i in range_constexpr(rounds(H, NQ)):
                h = q + fx.Int32(i * NQ)
                if const_expr((i + 1) * NQ <= H):
                    put_head(fx.Int64(h))
                else:
                    if h < fx.Int32(H):
                        put_head(fx.Int64(h))
                    if h >= fx.Int32(H):
                        for _ in range_constexpr(len(pieces)):
                            put(
                                dc,
                                peer,
                                pb + fx.Int64(pad_off),
                                my_base + fx.Int64(pad_off),
                                fx.Int64(PAD_BYTES),
                                q,
                            )

    @flyc.jit
    def launch(
        dc: fx.Int64,
        pbases: fx.Int64,
        my_base: fx.Int64,
        rank: fx.Int32,
        stream: fx.Stream,
    ):
        put_kernel(dc, pbases, my_base, rank).launch(
            grid=(1, 1, 1), block=(64, 1, 1), stream=stream
        )

    return launch


def build_gda_head_put_kernel(R, NQ, H, pieces, pad_off, name):
    """build_sdma_head_put_kernel over RDMA, with offsets relative to one MORI window: one
    wavefront per (peer, queue), lane 0 only, because MORI merges the puts of a warp's lanes to
    one peer into one signal. Queue q uses QP context q and bumps the peer's signal
    rank * NQ + q for each piece. launch(dc, win, rank)."""
    import mori.cco.device.flydsl as cco

    @flyc.kernel(name=name, known_block_size=[64, 1, 1])
    def put_kernel(dc: fx.Int64, win: fx.Int64, rank: fx.Int32):
        b = fx.Int32(gpu.block_id("x"))
        lane = fx.Int32(gpu.thread_id("x"))
        if lane < fx.Int32(1):
            q = b % fx.Int32(NQ)
            peer, slot, idx = _peer_indices(rank, b // fx.Int32(NQ), R)
            sid = rank * fx.Int32(NQ) + q
            # The GDA handle takes its QP context at compile time.
            for qc in range_constexpr(NQ):
                if q == fx.Int32(qc):
                    gda = cco.DevComm(dc).gda(qc)
                    for i in range_constexpr(rounds(H, NQ)):
                        h = qc + i * NQ
                        for piece in pieces:
                            src, dst, nbytes = _piece_or_pad(
                                piece, h, H, idx, slot, pad_off
                            )
                            gda.put(
                                peer,
                                win,
                                dst,
                                win,
                                src,
                                fx.Int64(nbytes),
                                signal_op=cco.SignalOp.INC,
                                signal_id=sid,
                                coop=cco.CoopScope.THREAD,
                                thread_mode=cco.ThreadMode.INDEPENDENT,
                            )

    @flyc.jit
    def launch(dc: fx.Int64, win: fx.Int64, rank: fx.Int32, stream: fx.Stream):
        put_kernel(dc, win, rank).launch(
            grid=((R - 1) * NQ, 1, 1), block=(64, 1, 1), stream=stream
        )

    return launch


def _slots_kernel(name, R, NQ, slot_of):
    """launch(dc, out, vals): out [R * NQ] int64 <- the address of the counter for (sender,
    queue), vals [R * NQ] int32 <- its value. A null signal buffer (MORI without a usable
    NIC) leaves vals unwritten; the host checks out."""

    @flyc.kernel(name=name, known_block_size=[64, 1, 1])
    def slots_kernel(dc: fx.Int64, out: fx.Int64, vals: fx.Int64):
        lane = fx.Int32(gpu.thread_id("x"))
        if lane < fx.Int32(R * NQ):
            a = fx.Int64(slot_of(dc, lane))
            fx.ptr_store(
                fx.as_ir_value(a), _gptr(T.i64, out + fx.Int64(lane) * fx.Int64(8), 8)
            )
            if fx.Int64(slot_of(dc, fx.Int32(0))) > fx.Int64(0):
                v = fx.Int32(
                    fx.generic_load(
                        _gptr(T.i32, a, 4),
                        dtype=fx.Int32,
                        memory_order=fx.AtomicOrdering.Monotonic,
                        syncscope="one-as",
                        volatile=True,
                    )
                )
                fx.ptr_store(
                    fx.as_ir_value(v),
                    _gptr(T.i32, vals + fx.Int64(lane) * fx.Int64(4), 4),
                )

    @flyc.jit
    def launch(dc: fx.Int64, out: fx.Int64, vals: fx.Int64, stream: fx.Stream):
        slots_kernel(dc, out, vals).launch(
            grid=(1, 1, 1), block=(64, 1, 1), stream=stream
        )

    return launch


def build_sdma_slots_kernel(R, NQ):
    sig_slot = link_extern(
        ffi("ring_sdma_signal_slot", ["uint64", "int32", "int32"], "uint64"),
        bitcode_path=shim_bitcode(),
    )
    return _slots_kernel(
        f"arrival_sdma_slots_r{R}_q{NQ}",
        R,
        NQ,
        lambda dc, i: sig_slot(dc, i // fx.Int32(NQ), i % fx.Int32(NQ)),
    )


def build_gda_slots_kernel(R, NQ):
    sig_slot = link_extern(
        ffi("ring_gda_signal_slot", ["uint64", "int32"], "uint64"),
        bitcode_path=shim_bitcode(),
    )
    return _slots_kernel(f"arrival_gda_slots_r{R}_q{NQ}", R, NQ, sig_slot)
