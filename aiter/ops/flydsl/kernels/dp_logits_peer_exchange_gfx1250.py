# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Pure-FlyDSL gfx1250 DP-sharded logits peer exchange ([W * max_rows, V/W] -> [local_rows, V]).

Eliminates both the D2D staging copy (by letting ``tgemm.mm(..., out=inbox_view)``
write directly into the symmetric IPC/VMM/SymmMem inbox) and the 75% redundant
cross-GPU / HBM write amplification of ``all_gather(dim=1)`` on DP decode:
  1. Start barrier: one CTA on each of the 8 XCDs (covering both AID0 and AID1
     GL2s) executes ``global_wb scope:SCOPE_SYS`` + ``s_wait_storecnt 0``; the
     8th XCD leader pushes ``start_slots[my_rank] = phase`` to the ``W - 1``
     peers (only ``W - 1`` cross-socket stores per GPU), waits for peers' start
     flags, and releases all local CTAs via ``local_go`` in local GL2.
  2. Data pull: ``step == 0`` (always ``my_rank``) reads local RW memory via
     CU-scope NT ``b128`` loads; ``step in 1..W-1`` (remote peers) issues
     ``global_load_b128 ... th:TH_LOAD_NT scope:SCOPE_SYS`` so peer NC pages
     always victimize any cached block and refetch fresh lines from the peer
     coherent domain (with ``TH_LOAD_NT`` replacement hint).
  3. End barrier: each CTA drains ``s_wait_loadcnt 0`` and increments local
     ``done_cnt``, exiting immediately except for the final CTA
     (``(old_done & (N_BLOCKS - 1)) == N_BLOCKS - 1``), which completes the
     cross-rank ``end_slots`` handshake (100% occupancy-independent).
"""

from __future__ import annotations

import atexit
import json
import os
from pathlib import Path

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import arith, range_constexpr
from flydsl.expr.typing import Int32, Int64, T

from aiter.ops.flydsl.kernels import communication_ops_ext as comm_ops
from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import workgroup_barrier
from aiter.ops.flydsl.kernels.tensor_shim import _preload_compiled, _run_compiled

N_BLOCKS = 256
BLOCK_THREADS = 256
BLOCKS_PER_ROW = 16
ROWS_PER_STEP = N_BLOCKS // BLOCKS_PER_ROW
COL_STRIDE = (
    BLOCKS_PER_ROW * BLOCK_THREADS
)  # 4096 16-byte packs = 32768 fp16/bf16 elems
N_XCD_LEADERS = 8  # blocks 0..7 map across all 8 XCDs (both AID0 and AID1)

# Sync state offsets at sync_offset (total 4 KiB; 256 B GL2 lines / 64 B sectors):
#   +0   .. +63 : start_slots[0..7] (8 x i64)
#   +256 .. +319: end_slots[0..7]   (8 x i64)
#   +512        : local_phase       (i64, monotonic step counter)
#   +768        : wb_cnt            (i64, monotonic XCD writeback counter)
#   +1024       : local_go          (i64, monotonic local release flag)
#   +1280       : done_cnt          (i64, monotonic CTA completion counter)
SYNC_OFF_START = 0
SYNC_OFF_END = 256
SYNC_OFF_PHASE = 512
SYNC_OFF_WB_CNT = 768
SYNC_OFF_LOCAL_GO = 1024
SYNC_OFF_DONE_CNT = 1280
SYNC_REGION_BYTES = 4096

_LAUNCHERS: dict[tuple[int, int], object] = {}
_ENABLED = False
_SEALED = False
_ATEXIT_REGISTERED = False
_RANK = 0
_STATS: dict[str, int] = {
    "hits": 0,
    "sealed_fallbacks": 0,
}


def mark_dp_logits_peer_exchange_enabled(rank: int = 0) -> None:
    global _ENABLED, _ATEXIT_REGISTERED, _RANK
    _ENABLED = True
    _RANK = int(rank)
    if not _ATEXIT_REGISTERED:
        _ATEXIT_REGISTERED = True
        atexit.register(_emit_atexit_stats)


def _emit_atexit_stats() -> None:
    raw = os.environ.get("AITER_DP_LOGITS_STATS_FILE", "").strip()
    if not raw or not _ENABLED:
        return
    try:
        base = Path(raw)
        payload = json.dumps(dp_logits_peer_exchange_stats()) + "\n"
        dev_path = base.with_name(f"{base.stem}.dev{_RANK}{base.suffix or '.json'}")
        tmp = dev_path.with_name(f"{dev_path.name}.{os.getpid()}.tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, dev_path)
        if _RANK == 0:
            tmp0 = base.with_name(f"{base.name}.{os.getpid()}.tmp")
            tmp0.write_text(payload, encoding="utf-8")
            os.replace(tmp0, base)
    except OSError:
        pass


def _maybe_flush_live_stats(hits: int) -> None:
    if _RANK != 0 or (hits != 1 and (hits & 4095) != 0):
        return
    if not os.environ.get("AITER_DP_LOGITS_STATS_FILE", "").strip():
        return
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return
    _emit_atexit_stats()


def seal_dp_logits_peer_exchange(sealed: bool = True) -> None:
    """Forbid post-init JIT compilation of DP logits peer-exchange kernels."""
    global _SEALED
    _SEALED = bool(sealed)


def dp_logits_peer_exchange_stats() -> dict:
    return {
        "enabled": _ENABLED,
        "sealed": _SEALED,
        "hits": _STATS["hits"],
        "sealed_fallbacks": _STATS["sealed_fallbacks"],
    }


def reset_dp_logits_peer_exchange_stats() -> None:
    _STATS["hits"] = 0
    _STATS["sealed_fallbacks"] = 0


def _global_wb_sys_gfx1250() -> None:
    """Write back dirty GL2 lines on this XCD/AID and wait for completion."""
    llvm.InlineAsmOp(
        None,
        [],
        "global_wb scope:SCOPE_SYS\ns_wait_storecnt 0",
        "",
        has_side_effects=True,
    )


def _load_v8i16_sys_nt_gfx1250(byte_addr_i64) -> fx.Vector:
    """128-bit SCOPE_SYS NT global load forcing coherent refetch on peer NC pages."""
    v4_ty = ir.VectorType.get([4], T.i32)
    res = llvm.InlineAsmOp(
        v4_ty,
        [fx.as_ir_value(fx.Int64(byte_addr_i64))],
        "global_load_b128 $0, $1, off th:TH_LOAD_NT scope:SCOPE_SYS",
        "=v,v",
        has_side_effects=True,
    ).result
    return fx.Vector(res).bitcast(fx.Int16)


def _make_dp_logits_peer_exchange_kernel(*, world_size: int, max_iters: int = 0):
    if world_size not in (2, 4, 8):
        raise ValueError(f"world_size must be 2, 4, or 8, got {world_size}")
    peer_mask = world_size - 1

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def dp_logits_peer_exchange_kernel(
        addr_out: Int64,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        p4: Int64,
        p5: Int64,
        p6: Int64,
        p7: Int64,
        sync_offset: Int64,
        my_rank: Int32,
        max_rows: Int32,
        local_rows: Int32,
        row_packs: Int32,
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        ptrs = (p0, p1, p2, p3, p4, p5, p6, p7)

        def select_peer(idx):
            acc = ptrs[0]
            for k in range_constexpr(1, world_size):
                acc = (idx == fx.Int32(k)).select(ptrs[k], acc)
            return acc

        my_base = select_peer(my_rank)
        my_sync = my_base + sync_offset

        # 1. Start barrier: blocks 0..7 flush both AIDs' GL2s, the 8th leader
        #    exchanges cross-rank start flags, and all 256 blocks wait on local_go.
        if tid == 0:
            my_phase = comm_ops.load_i64_global_agent(
                my_sync + fx.Int64(SYNC_OFF_PHASE)
            ) + arith.constant(1, type=T.i64)
            if bid < N_XCD_LEADERS:
                _global_wb_sys_gfx1250()
                old_wb = fx.Int64(
                    comm_ops.atomic_add_agent(
                        my_sync + fx.Int64(SYNC_OFF_WB_CNT),
                        arith.constant(1, type=T.i64),
                    )
                )
                if (old_wb & fx.Int64(N_XCD_LEADERS - 1)) == fx.Int64(
                    N_XCD_LEADERS - 1
                ):
                    for k in range_constexpr(world_size):
                        if fx.Int32(k) != my_rank:
                            comm_ops.store_i64_global_system(
                                ptrs[k]
                                + sync_offset
                                + fx.Int64(SYNC_OFF_START)
                                + fx.Int64(my_rank) * 8,
                                my_phase,
                            )
                    for k in range_constexpr(world_size):
                        if fx.Int32(k) != my_rank:
                            comm_ops.spin_until_ge_i64(
                                my_sync + fx.Int64(SYNC_OFF_START + k * 8),
                                my_phase,
                                max_iters=max_iters,
                            )
                    comm_ops.store_i64_global_agent_release(
                        my_sync + fx.Int64(SYNC_OFF_LOCAL_GO),
                        my_phase,
                    )
            comm_ops.spin_until_ge_i64_agent(
                my_sync + fx.Int64(SYNC_OFF_LOCAL_GO),
                my_phase,
                max_iters=max_iters,
                sleep=False,
            )
        workgroup_barrier()

        # 2. Zero-divide coalesced P2P pull of [local_rows, world_size * row_packs]
        #    16-byte packs: step 0 is local self (CU-scope NT), steps 1..W-1 are
        #    remote peers (SCOPE_SYS NT bypassing reader GL2).
        i16_global = fx.PointerType.get(
            elem_ty=fx.Int16.ir_type,
            address_space=fx.AddressSpace.Global,
            alignment=16,
        )
        my_iter = fx.inttoptr(i16_global, my_base)
        out_iter = fx.inttoptr(i16_global, addr_out)
        row_lane = fx.Int32(bid >> fx.Int32(4))
        col_blk = fx.Int32(bid & fx.Int32(BLOCKS_PER_ROW - 1))
        r = fx.Int32(row_lane)
        while r < local_rows:
            c = fx.Int32((col_blk << fx.Int32(8)) + tid)
            while c < row_packs:
                src_pack = (
                    fx.Int64(my_rank) * fx.Int64(max_rows) + fx.Int64(r)
                ) * fx.Int64(row_packs) + fx.Int64(c)
                src_elem = src_pack * fx.Int64(8)
                src_byte = src_pack * fx.Int64(16)
                self_val = fx.Vector(
                    fx.generic_load(
                        fx.add_offset(my_iter, src_elem),
                        count=8,
                        nontemporal=True,
                    )
                )
                vals = [self_val]
                peers = [my_rank]
                for step in range_constexpr(1, world_size):
                    peer = (my_rank + fx.Int32(step)) & fx.Int32(peer_mask)
                    peers.append(peer)
                    vals.append(
                        _load_v8i16_sys_nt_gfx1250(select_peer(peer) + src_byte)
                    )
                fx.rocdl.s_wait_loadcnt(0)
                for step in range_constexpr(world_size):
                    dst_pack = (
                        fx.Int64(r) * fx.Int64(world_size) + fx.Int64(peers[step])
                    ) * fx.Int64(row_packs) + fx.Int64(c)
                    fx.ptr_store(
                        vals[step].ir_value(),
                        fx.add_offset(out_iter, dst_pack * fx.Int64(8)),
                    )
                c = c + fx.Int32(COL_STRIDE)
            r = r + fx.Int32(ROWS_PER_STEP)

        # 3. Occupancy-independent end barrier: blocks 0..254 exit immediately;
        #    only the final CTA completes the cross-rank end_slots handshake.
        fx.rocdl.s_wait_loadcnt(0)
        workgroup_barrier()
        if tid == 0:
            old_done = fx.Int64(
                comm_ops.atomic_add_agent(
                    my_sync + fx.Int64(SYNC_OFF_DONE_CNT),
                    arith.constant(1, type=T.i64),
                )
            )
            if (old_done & fx.Int64(N_BLOCKS - 1)) == fx.Int64(N_BLOCKS - 1):
                end_phase = comm_ops.load_i64_global_agent(
                    my_sync + fx.Int64(SYNC_OFF_PHASE)
                ) + arith.constant(1, type=T.i64)
                for k in range_constexpr(world_size):
                    if fx.Int32(k) != my_rank:
                        comm_ops.store_i64_global_system(
                            ptrs[k]
                            + sync_offset
                            + fx.Int64(SYNC_OFF_END)
                            + fx.Int64(my_rank) * 8,
                            end_phase,
                        )
                for k in range_constexpr(world_size):
                    if fx.Int32(k) != my_rank:
                        comm_ops.spin_until_ge_i64(
                            my_sync + fx.Int64(SYNC_OFF_END + k * 8),
                            end_phase,
                            max_iters=max_iters,
                        )
                comm_ops.store_i64_global_agent_release(
                    my_sync + fx.Int64(SYNC_OFF_PHASE),
                    end_phase,
                )

    @flyc.jit
    def run(
        addr_out: Int64,
        p0: Int64,
        p1: Int64,
        p2: Int64,
        p3: Int64,
        p4: Int64,
        p5: Int64,
        p6: Int64,
        p7: Int64,
        sync_offset: Int64,
        my_rank: Int32,
        max_rows: Int32,
        local_rows: Int32,
        row_packs: Int32,
        stream=fx.Stream(None),  # noqa: B008
    ):
        dp_logits_peer_exchange_kernel(
            addr_out,
            p0,
            p1,
            p2,
            p3,
            p4,
            p5,
            p6,
            p7,
            sync_offset,
            my_rank,
            max_rows,
            local_rows,
            row_packs,
        ).launch(
            grid=(N_BLOCKS, 1, 1),
            block=[BLOCK_THREADS, 1, 1],
            stream=stream,
        )

    return run


def _get_launcher(world_size: int, max_iters_override: int | None = None):
    max_iters = (
        max(0, int(os.environ.get("AITER_DP_LOGITS_SYNC_MAX_ITERS", "0") or "0"))
        if max_iters_override is None
        else max(0, int(max_iters_override))
    )
    key = (int(world_size), max_iters)
    fn = _LAUNCHERS.get(key)
    if fn is None:
        fn = _make_dp_logits_peer_exchange_kernel(
            world_size=int(world_size), max_iters=max_iters
        )
        _LAUNCHERS[key] = fn
    return fn


def is_dp_logits_peer_exchange_compiled(world_size: int) -> bool:
    fn = _get_launcher(world_size)
    return getattr(fn, "_cf", None) is not None


def _pad_peer_ptrs(peer_ptrs: list[int] | tuple[int, ...]) -> tuple[int, ...]:
    padded = [int(p) for p in peer_ptrs] + [0] * (8 - len(peer_ptrs))
    return tuple(padded[:8])


def preload_dp_logits_peer_exchange(
    world_size: int, device: torch.device | None = None
) -> None:
    """Compile the launcher artifact on disk without dispatching any GPU kernel."""
    fn = _get_launcher(world_size)
    p0, p1, p2, p3, p4, p5, p6, p7 = _pad_peer_ptrs([0] * world_size)
    st = fx.Stream(torch.cuda.current_stream(device))
    _preload_compiled(fn, 0, p0, p1, p2, p3, p4, p5, p6, p7, 0, 0, 0, 0, 1, st)


def launch_dp_logits_peer_exchange(
    out: torch.Tensor,
    peer_ptrs: list[int] | tuple[int, ...],
    sync_offset: int,
    my_rank: int,
    max_rows: int,
    local_rows: int,
    row_packs: int,
    stream: torch.cuda.Stream | None = None,
    *,
    precompile: bool = False,
) -> bool:
    """Launch the peer exchange into ``out``; returns False if sealed and uncompiled."""
    world_size = len(peer_ptrs)
    fn = _get_launcher(world_size)
    if _SEALED and not precompile and getattr(fn, "_cf", None) is None:
        _STATS["sealed_fallbacks"] += 1
        return False
    p0, p1, p2, p3, p4, p5, p6, p7 = _pad_peer_ptrs(peer_ptrs)
    cur_stream = torch.cuda.current_stream(out.device) if stream is None else stream
    _run_compiled(
        fn,
        out.data_ptr(),
        p0,
        p1,
        p2,
        p3,
        p4,
        p5,
        p6,
        p7,
        int(sync_offset),
        int(my_rank),
        int(max_rows),
        int(local_rows),
        int(row_packs),
        fx.Stream(cur_stream),
    )
    if not precompile:
        _STATS["hits"] += 1
        _maybe_flush_live_stats(_STATS["hits"])
    return True
