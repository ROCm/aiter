# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Equal-split all-to-all on the copy engines (SDMA), gfx1250.

``torch.distributed.all_to_all_single`` semantics on a fixed pair of buffers:
a rank's input is ``world`` equal chunks, chunk j going to rank j; its output is
``world`` chunks, chunk i the one rank i sent it. No CU moves the bytes: a
one-workgroup kernel posts the puts on MORI's SDMA queues (``SdmaComm``,
``num_queues`` per peer, each chunk split across them), a second one waits for
every peer's puts to land and for its own puts to finish reading the send
region. The rank's own chunk is a same-device copy, by
default a CU copy (``own_copy="cu"``: ~20 us for 47 MiB, overlapping the SDMA
transfers). ``own_copy="sdma"`` uses ``hipMemcpyAsync`` of kind
``hipMemcpyDeviceToDeviceNoCU`` instead, but on gfx1250 that copy next to
``num_queues >= 4`` MORI queues stalls the puts for ~2.5 ms a call (measured:
121 us -> 2626 us at 47 MiB chunks); with one queue it costs ~20 us more than
the CU copy.

Everything a call needs between launches (its epoch, the per-(peer, queue)
signal counts it has consumed, the peers' ready flags) lives on the device, so
the calls can be captured in a CUDA/HIP graph -- which RCCL's all_to_all_single
cannot be on gfx1250 (the reason ATOM's DP lm_head gathers the full logits
instead of exchanging them).

``layout="rows"`` is the DP lm_head logits exchange: every rank holds
[world * R, C] (all ranks' rows on its vocab slice), split by rows, and needs
[R, world * C], the blocks concatenated by columns. A block is contiguous on the
sender but strided on the receiver, so a linear copy needs a permute afterwards
that costs as much as the transfer (R=768, C=32320 bf16: 118 us + 108 us). One
2D SDMA copy per peer writes it in place instead: R rows of C * 2 bytes, source
pitch C * 2, destination pitch world * C * 2. MORI cuts a copy past one gfx1250
rect packet into packets (64Ki elements a row, 64Ki rows, 16Ki once a pitch
past the 16-bit field takes the slice pitch), so the guard only keeps the
output pitch under 2^31 bytes. MORI exposes the 2D copy
on raw pointers, with a remote signal, only as ``cco_sdma_put2d_ptr__thread``
(ROCm/mori#1202); the constructor checks MORI's device bitcode for it. One
queue a peer: more add a 2D submission each and no bandwidth (R=768: 118.8 us
with 1, 124.8 with 4, 153 with 8).

Measured on 4x MI455X, zero-copy, us a call (R=768 sends 142 MiB a rank; the
fabric's ceiling, ~1.49 TB/s sent a rank, is ~100 us there):

    R       RCCL a2a+permute  CU a2a_gfx1250  stacked+permute  rows (2D)
    6             43                35              31            21
    24           144                35              35            24
    768          279               156             227           117
    1536         482               291             420           211

At R <= 12 the custom Lamport all-gather (~15 us) beats every all-to-all here:
the post, own-copy and wait kernels plus the READY round trip floor "rows" at
~19 us.

Contract (as MORI's SdmaAllGatherOp): construction is collective; every rank
makes the same calls in the same order with the same chunk size; when a rank
calls again it is done reading its previous output. The post kernel stores
"ready for epoch e" into every peer and writes into a peer only once that peer
has said the same, so a late reader is never overwritten. The wait kernel
returns only once this rank's own puts have drained, so its send region may be
written again right after it (the copy-in of the next call, or a producer
writing ``send_view``): a put still reading it would otherwise send the next
call's bytes.

No ``from __future__ import annotations`` here: FlyDSL reads the kernels'
``fx.Int64`` annotations as objects; as strings they become 32-bit arguments.
"""

import ctypes
import functools
import importlib.metadata

import torch
import torch.distributed as dist

from .communication import SdmaComm, sdma_bitcode

_HIP_MEMCPY_D2D_NO_CU = 1024  # hipMemcpyDeviceToDeviceNoCU (hip/driver_types.h)
_ALIGN = 256  # every chunk starts 256-byte aligned in the send / recv regions
_PART_ALIGN = 16  # SDMA linear copies: 16-byte granules
_BLOCK = 64  # threads of the two kernels; thread p serves peer p
_WAVE = 32  # gfx1250
_SDMA_REMOTE_SIGNAL = 1 << 3  # mori.cco.device.ops.SdmaFlags.REMOTE_SIGNAL
_SPIN_LIMIT = 1 << 26  # polls before a wait gives up (s_sleep 1 apiece: seconds)

# ctrl region, int32 words
_EPOCH = 0  # last epoch this rank posted
_FAULT = 1  # nonzero: a spin gave up (the call's output is invalid)
_READY = 16  # [world]: READY[p] = the last epoch peer p declared itself ready for
# then EXPECT[world][nq]: the signal count consumed so far from (peer, queue)


def _round_up(x: int, a: int) -> int:
    return -(-int(x) // a) * a


@functools.cache
def _hip():
    lib = ctypes.CDLL("libamdhip64.so")
    lib.hipMemcpyAsync.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.hipMemcpyAsync.restype = ctypes.c_int
    return lib


@functools.cache
def _bitcode_has(symbol: str) -> bool:
    with open(sdma_bitcode(), "rb") as f:
        return symbol.encode() in f.read()


def mori_refusal(layout: str = "stacked") -> str:
    """Why the installed MORI cannot run ``SdmaAllToAll(layout=...)``, or "".

    Checked before any kernel is loaded: one linked against a missing MORI
    function compiles, then fails to load, and leaves a HIP error that the next
    torch launch reports as its own."""
    try:
        path = sdma_bitcode()
    except Exception as exc:  # noqa: BLE001 (the reason is the return value)
        return f"MORI SDMA is unavailable: {type(exc).__name__}: {exc}"
    need = ["cco_sdma_quiet_queue"]
    if layout == "rows":
        need.append("cco_sdma_put2d_ptr__thread")
    missing = [s for s in need if not _bitcode_has(s)]
    if not missing:
        return ""
    try:
        version = importlib.metadata.version("amd_mori")
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"
    return (
        f"the installed MORI ({version}) lacks {', '.join(missing)} in {path}; the "
        f"SDMA all-to-all (layout={layout!r}) needs a MORI main that includes "
        "ROCm/mori#1202 (merged 2026-12-11), built with BUILD_CCO_SDMA=ON"
    )


@functools.cache
def _kernels(rank: int, world: int, nq: int):
    """(post, wait) FlyDSL launchers for this rank; see the module docstring."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.compiler.extern_link import link_extern
    from flydsl.expr import gpu, range_constexpr, rocdl
    from flydsl.expr.extern import ffi
    from flydsl.expr.typing import T

    from .flydsl.kernels.mega_moe_tp.common import (
        before,
        bld,
        g_ld_sys,
        g_st_sys,
        i32,
        rsrc,
    )

    if world > _BLOCK:
        raise ValueError(f"world={world} > {_BLOCK}")
    bc = sdma_bitcode()
    put_ptr = link_extern(
        ffi(
            "cco_sdma_put_ptr_rsig__thread",
            ["uint64", "int32", "uint64", "uint64", "uint64", "int32"],
            "int32",
        ),
        bitcode_path=bc,
    )
    sig_slot = link_extern(
        ffi("cco_sdma_signal_slot", ["uint64", "int32", "int32"], "uint64"),
        bitcode_path=bc,
    )
    # drains one of this rank's (peer, queue) SDMA queues: every put posted on
    # it has finished, so it no longer reads the send region
    quiet_queue = link_extern(
        ffi("cco_sdma_quiet_queue", ["uint64", "int32", "int32"], "int32"),
        bitcode_path=bc,
    )
    put2d_ptr = link_extern(
        ffi(
            "cco_sdma_put2d_ptr__thread",
            ["uint64", "int32", "uint64", "int32", "uint64", "int32"]
            + ["int32", "int32", "int32", "int32"],
            "int32",
        ),
        bitcode_path=bc,
    )
    tag = f"r{rank}_w{world}_q{nq}"

    @flyc.jit
    def spin_until(addr, target, fault):
        # the u32 at addr reaches target (wrap-safe), or flag a fault after
        # _SPIN_LIMIT polls (a poll count, as MORI's SdmaAllGatherOp: gfx1250
        # has no s_memrealtime for a wall-clock deadline)
        cur = g_ld_sys(addr)
        polls = i32(0)
        while before(cur, target) & (polls < i32(_SPIN_LIMIT)):
            rocdl.s_sleep(1)
            cur = g_ld_sys(addr)
            polls = polls + i32(1)
        if before(cur, target):
            g_st_sys(fault, i32(1))

    @flyc.kernel(name=f"aiter_sdma_a2a_post_{tag}", known_block_size=[_BLOCK, 1, 1])
    def post_kernel(
        dc: fx.Int64,
        bases: fx.Int64,
        base: fx.Int64,
        off_send: fx.Int64,
        off_recv: fx.Int64,
        off_ctrl: fx.Int64,
        chunk: fx.Int64,
        part: fx.Int64,
        live: fx.Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        ctrl = base + off_ctrl
        fault = ctrl + fx.Int64(4 * _FAULT)
        epoch = g_ld_sys(ctrl + fx.Int64(4 * _EPOCH)) + i32(1)
        rpb = rsrc(bases)
        if live == i32(1):  # noqa: SIM102 (each `if` is a device branch)
            if tid < i32(world):  # noqa: SIM102 (each `if` is a device branch)
                if tid != i32(rank):
                    peer = fx.Int64(bld(rpb, tid * i32(8), 0, T.i64))
                    # my receive region is free for this epoch: tell the peer
                    g_st_sys(peer + off_ctrl + fx.Int64(4 * (_READY + rank)), epoch)
                    # write into the peer only once it has said the same
                    spin_until(
                        ctrl + fx.Int64(4 * _READY) + fx.Int64(tid) * fx.Int64(4),
                        epoch,
                        fault,
                    )
                    # my chunk for the peer -> my slot of its receive region,
                    # split over the queues (one poster per (peer, queue): MORI
                    # loses remote signals of concurrent puts on one queue)
                    src = base + off_send + chunk * fx.Int64(tid)
                    dst = peer + off_recv + chunk * fx.Int64(rank)
                    # the last queue takes the remainder; a list, not an `if`:
                    # FlyDSL turns every `if` in a kernel into a device branch
                    sizes = [part] * (nq - 1) + [chunk - part * fx.Int64(nq - 1)]
                    for q in range_constexpr(nq):
                        off = part * fx.Int64(q)
                        put_ptr(dc, tid, dst + off, src + off, sizes[q], i32(q))
        gpu.barrier()
        if live == i32(1):  # noqa: SIM102 (each `if` is a device branch)
            if tid == i32(0):
                g_st_sys(ctrl + fx.Int64(4 * _EPOCH), epoch)

    # post2d: one wave per (peer, queue). Lanes of one wave posting to different
    # (peer, queue) are submitted one group after another (~3.5 us per 2D group),
    # waves run side by side; still one poster per (peer, queue).
    block2d = world * nq * _WAVE
    if block2d > 1024:
        raise ValueError(f"world={world} x num_queues={nq}: > 1024 threads")

    @flyc.kernel(name=f"aiter_sdma_a2a_post2d_{tag}", known_block_size=[block2d, 1, 1])
    def post2d_kernel(
        dc: fx.Int64,
        bases: fx.Int64,
        base: fx.Int64,
        off_send: fx.Int64,
        off_recv: fx.Int64,
        off_ctrl: fx.Int64,
        chunk: fx.Int64,
        row_bytes: fx.Int32,
        rows: fx.Int32,
        part_rows: fx.Int32,
        live: fx.Int32,
    ):
        # post_kernel with layout="rows": my chunk for the peer (rows x
        # row_bytes) lands as columns rank * row_bytes .. of the peer's
        # [rows, world * row_bytes] receive region; part_rows rows a queue,
        # the last queue takes the remainder
        tid = fx.Int32(gpu.thread_id("x"))
        slot = tid // i32(_WAVE)
        p = slot // i32(nq)
        q = slot - p * i32(nq)
        ctrl = base + off_ctrl
        fault = ctrl + fx.Int64(4 * _FAULT)
        epoch = g_ld_sys(ctrl + fx.Int64(4 * _EPOCH)) + i32(1)
        rpb = rsrc(bases)
        dpitch = row_bytes * i32(world)
        # q // (nq - 1) is 1 on the last queue only (no `if`: a device branch)
        last = q // i32(nq - 1) if nq > 1 else i32(1)
        height = part_rows + last * (rows - part_rows * i32(nq))
        if live == i32(1):  # noqa: SIM102 (each `if` is a device branch)
            if tid - slot * i32(_WAVE) == i32(0):  # noqa: SIM102
                if p != i32(rank):
                    peer = fx.Int64(bld(rpb, p * i32(8), 0, T.i64))
                    if q == i32(0):
                        g_st_sys(peer + off_ctrl + fx.Int64(4 * (_READY + rank)), epoch)
                    spin_until(
                        ctrl + fx.Int64(4 * _READY) + fx.Int64(p) * fx.Int64(4),
                        epoch,
                        fault,
                    )
                    y = fx.Int64(part_rows * q)
                    put2d_ptr(
                        dc,
                        p,
                        peer
                        + off_recv
                        + fx.Int64(row_bytes) * fx.Int64(rank)
                        + y * fx.Int64(dpitch),
                        dpitch,
                        base + off_send + chunk * fx.Int64(p) + y * fx.Int64(row_bytes),
                        row_bytes,
                        row_bytes,
                        height,
                        q,
                        _SDMA_REMOTE_SIGNAL,
                    )
        gpu.barrier()
        if live == i32(1):  # noqa: SIM102 (each `if` is a device branch)
            if tid == i32(0):
                g_st_sys(ctrl + fx.Int64(4 * _EPOCH), epoch)

    # wait: one thread per (peer, queue) -- more than _BLOCK pairs take a
    # second lap. A thread waits for the peer's put on that queue to land here,
    # then drains its own put to the peer on that queue: wait returns only once
    # the send region is no longer read, so the next call (or a producer
    # writing send_view) may overwrite it. The puts both ways start on the same
    # READY round trip and move the same chunk, so the drain mostly finds the
    # queue idle: one read of its pointers. After a fault (a peer never
    # arrived) the drain is skipped: MORI's has no bound, and the outputs are
    # invalid anyway.
    pairs = world * nq
    laps = (pairs + _BLOCK - 1) // _BLOCK

    @flyc.kernel(name=f"aiter_sdma_a2a_wait_{tag}", known_block_size=[_BLOCK, 1, 1])
    def wait_kernel(dc: fx.Int64, base: fx.Int64, off_ctrl: fx.Int64, live: fx.Int32):
        tid = fx.Int32(gpu.thread_id("x"))
        ctrl = base + off_ctrl
        fault = ctrl + fx.Int64(4 * _FAULT)
        if live == i32(1):
            for lap in range_constexpr(laps):
                t = tid + i32(lap * _BLOCK)
                p = t // i32(nq)
                q = t - p * i32(nq)
                if t < i32(pairs):  # noqa: SIM102 (each `if` is a device branch)
                    if p != i32(rank):
                        # EXPECT[p][q]: one put per (peer, queue) a call
                        cnt = ctrl + (
                            fx.Int64(_READY + world) + fx.Int64(t)
                        ) * fx.Int64(4)
                        want = g_ld_sys(cnt) + i32(1)
                        spin_until(fx.Int64(sig_slot(dc, p, q)), want, fault)
                        g_st_sys(cnt, want)
                        if g_ld_sys(fault) == i32(0):
                            quiet_queue(dc, p, q)
        gpu.barrier()

    @flyc.jit
    def post(
        dc: fx.Int64,
        bases: fx.Int64,
        base: fx.Int64,
        off_send: fx.Int64,
        off_recv: fx.Int64,
        off_ctrl: fx.Int64,
        chunk: fx.Int64,
        part: fx.Int64,
        live: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        post_kernel(
            dc, bases, base, off_send, off_recv, off_ctrl, chunk, part, live
        ).launch(grid=(1, 1, 1), block=[_BLOCK, 1, 1], stream=stream)

    @flyc.jit
    def post2d(
        dc: fx.Int64,
        bases: fx.Int64,
        base: fx.Int64,
        off_send: fx.Int64,
        off_recv: fx.Int64,
        off_ctrl: fx.Int64,
        chunk: fx.Int64,
        row_bytes: fx.Int32,
        rows: fx.Int32,
        part_rows: fx.Int32,
        live: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        post2d_kernel(
            dc,
            bases,
            base,
            off_send,
            off_recv,
            off_ctrl,
            chunk,
            row_bytes,
            rows,
            part_rows,
            live,
        ).launch(grid=(1, 1, 1), block=[block2d, 1, 1], stream=stream)

    @flyc.jit
    def wait(
        dc: fx.Int64,
        base: fx.Int64,
        off_ctrl: fx.Int64,
        live: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        wait_kernel(dc, base, off_ctrl, live).launch(
            grid=(1, 1, 1), block=[_BLOCK, 1, 1], stream=stream
        )

    return flyc, fx, post, post2d, wait


class SdmaAllToAll:
    """Equal-split all-to-all of up to ``max_chunk_bytes`` per (rank, peer) over SDMA.

    ``send_view`` / ``recv_view`` are views of the fixed regions: a producer can
    write its input straight into ``send_view`` (no copy-in), and the output of
    a call stays in ``recv_view`` until the next call. ``all_to_all(inp)`` copies
    ``inp`` in first when it is not already the send view, which costs a third
    more at large R (R=768, "rows": 173 us vs 117 us).

    ``layout="rows"``: the input is a [world * R, C] matrix and the output is
    [R, world * C] (chunk i at columns i * C ..), the gather of the lm_head
    logits, written in place by 2D SDMA copies instead of a permute afterwards.
    Needs MORI's ``cco_sdma_put2d_ptr__thread`` (ROCm/mori#1202) and
    R >= num_queues."""

    def __init__(
        self,
        max_chunk_bytes: int,
        *,
        group=None,
        num_queues: int = 4,
        own_copy: str = "cu",
        layout: str = "stacked",
        device=None,
    ):
        if own_copy not in ("cu", "sdma"):
            raise ValueError(f"own_copy={own_copy!r}: 'cu' or 'sdma'")
        if layout not in ("stacked", "rows"):
            raise ValueError(f"layout={layout!r}: 'stacked' or 'rows'")
        if layout == "rows" and own_copy != "cu":
            raise ValueError("layout='rows' copies the own chunk with the CU")
        refusal = mori_refusal(layout)
        if refusal:
            raise RuntimeError(refusal)
        self.own_copy = own_copy
        self.layout = layout
        self.comm = SdmaComm(group=group, num_queues=num_queues, device=device)
        self.group = group
        self.rank, self.world, self.nq = self.comm.rank, self.comm.world, num_queues
        self.cap = _round_up(max_chunk_bytes, _ALIGN)
        ctrl_words = _READY + self.world + self.world * num_queues
        self.comm.reserve("send", self.world * self.cap)
        self.comm.reserve("recv", self.world * self.cap)
        self.comm.reserve("ctrl", _round_up(4 * ctrl_words, _ALIGN))
        self.comm.commit()
        self.ctrl = self.comm.view("ctrl", (ctrl_words,), torch.int32)
        self.ctrl.zero_()
        torch.cuda.synchronize(self.comm.device)
        dist.barrier(group=group)  # every ctrl is zero before any peer stores into it
        self._offs = (
            self.comm.offset("send"),
            self.comm.offset("recv"),
            self.comm.offset("ctrl"),
        )
        flyc, fx, post, post2d, wait = _kernels(self.rank, self.world, num_queues)
        self._fx = fx
        stream = fx.Stream(torch.cuda.current_stream())
        dc, bases, base = (
            self.comm.dev_comm.ptr,
            self.comm.bases.data_ptr(),
            self.comm.base,
        )
        off_send, off_recv, off_ctrl = self._offs
        # flyc.compile launches the kernel on its example arguments: live=0 makes
        # that launch a no-op (a live one would post puts and bump the counters).
        if layout == "rows":
            self._post = flyc.compile(
                post2d,
                dc,
                bases,
                base,
                off_send,
                off_recv,
                off_ctrl,
                _ALIGN,
                _PART_ALIGN,
                num_queues,
                1,
                0,
                stream,
            )
        else:
            self._post = flyc.compile(
                post,
                dc,
                bases,
                base,
                off_send,
                off_recv,
                off_ctrl,
                _ALIGN,
                _PART_ALIGN,
                0,
                stream,
            )
        self._wait = flyc.compile(wait, dc, base, off_ctrl, 0, stream)
        torch.cuda.synchronize(self.comm.device)

    # ---- buffers -------------------------------------------------------------
    def send_view(self, shape, dtype: torch.dtype) -> torch.Tensor:
        return self.comm.view("send", shape, dtype)

    def recv_view(self, shape, dtype: torch.dtype) -> torch.Tensor:
        return self.comm.view("recv", shape, dtype)

    # ---- one call ------------------------------------------------------------
    def _chunk_of(self, nbytes: int) -> int:
        if nbytes % self.world:
            raise ValueError(f"{nbytes} bytes do not split into {self.world} chunks")
        chunk = nbytes // self.world
        if chunk % _PART_ALIGN or chunk < _PART_ALIGN * self.nq or chunk > self.cap:
            raise ValueError(
                f"chunk of {chunk} B: needs a multiple of {_PART_ALIGN} B, at least "
                f"{_PART_ALIGN * self.nq} B and at most {self.cap} B"
            )
        return chunk

    def start(self, nbytes: int, stream=None, row_bytes: int = 0) -> None:
        """Enqueue the posts of one all-to-all of ``nbytes`` (the whole input) and
        the own-chunk copy. The send region must hold the input in stream order.
        ``row_bytes``: the input's row size, for layout="rows"."""
        stream = stream or torch.cuda.current_stream()
        chunk = self._chunk_of(nbytes)
        off_send, off_recv, off_ctrl = self._offs
        c = self.comm
        if self.layout == "rows":
            self._start_rows(chunk, int(row_bytes), stream)
            return
        part = chunk // self.nq // _PART_ALIGN * _PART_ALIGN
        self._post(
            c.dev_comm.ptr,
            c.bases.data_ptr(),
            c.base,
            off_send,
            off_recv,
            off_ctrl,
            chunk,
            part,
            1,
            self._fx.Stream(stream),
        )
        own = self.rank * chunk
        if self.own_copy == "cu":
            with torch.cuda.stream(stream):
                c.storage[off_recv + own : off_recv + own + chunk].copy_(
                    c.storage[off_send + own : off_send + own + chunk]
                )
        else:
            err = _hip().hipMemcpyAsync(
                c.base + own + off_recv,
                c.base + own + off_send,
                chunk,
                _HIP_MEMCPY_D2D_NO_CU,
                ctypes.c_void_p(stream.cuda_stream),
            )
            if err:
                raise RuntimeError(f"hipMemcpyAsync (own chunk) failed: {err}")

    def _start_rows(self, chunk: int, row_bytes: int, stream) -> None:
        if row_bytes <= 0 or row_bytes % _PART_ALIGN or chunk % row_bytes:
            raise ValueError(
                f"row of {row_bytes} B: needs a multiple of {_PART_ALIGN} B "
                f"dividing the chunk ({chunk} B)"
            )
        rows = chunk // row_bytes
        if rows < self.nq or row_bytes * self.world >= 1 << 31:
            raise ValueError(
                f"{rows} rows of {row_bytes} B: needs >= {self.nq} rows and "
                "a 32-bit output pitch"
            )
        off_send, off_recv, off_ctrl = self._offs
        c = self.comm
        self._post(
            c.dev_comm.ptr,
            c.bases.data_ptr(),
            c.base,
            off_send,
            off_recv,
            off_ctrl,
            chunk,
            row_bytes,
            rows,
            rows // self.nq,
            1,
            self._fx.Stream(stream),
        )
        own = self.rank * chunk
        recv = c.storage[off_recv : off_recv + self.world * chunk]
        with torch.cuda.stream(stream):
            recv.view(rows, self.world, row_bytes)[:, self.rank].copy_(
                c.storage[off_send + own : off_send + own + chunk].view(rows, row_bytes)
            )

    def wait(self, stream=None) -> None:
        """Enqueue the wait for every peer's chunk of the last ``start``, and for
        this rank's own puts to drain (the send region is free once it returns)."""
        stream = stream or torch.cuda.current_stream()
        _, _, off_ctrl = self._offs
        self._wait(
            self.comm.dev_comm.ptr, self.comm.base, off_ctrl, 1, self._fx.Stream(stream)
        )

    def all_to_all(self, inp: torch.Tensor) -> torch.Tensor:
        """``all_to_all_single`` of ``inp`` (contiguous, dim 0 split in ``world``
        equal parts). Returns the receive view, valid until the next call:
        ``inp``'s shape, or [R, world * C] for layout="rows" (``inp`` 2D)."""
        if not inp.is_contiguous():
            raise ValueError("input must be contiguous")
        send = self.send_view(inp.shape, inp.dtype)
        if inp.data_ptr() != send.data_ptr():
            send.copy_(inp)
        if self.layout == "rows":
            if inp.dim() != 2 or inp.shape[0] % self.world:
                raise ValueError("layout='rows' takes a [world * R, C] input")
            row_bytes = inp.shape[1] * inp.element_size()
            self.start(inp.numel() * inp.element_size(), row_bytes=row_bytes)
            self.wait()
            return self.recv_view(
                (inp.shape[0] // self.world, inp.shape[1] * self.world), inp.dtype
            )
        self.start(inp.numel() * inp.element_size())
        self.wait()
        return self.recv_view(inp.shape, inp.dtype)

    @property
    def faulted(self) -> bool:
        """A spin gave up (some peer never arrived): outputs since are invalid."""
        return bool(self.ctrl[_FAULT].item())

    def close(self) -> None:
        self.comm.close()
