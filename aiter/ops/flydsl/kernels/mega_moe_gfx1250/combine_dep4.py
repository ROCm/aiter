# Copyright © Advanced Micro Devices, Inc. All rights reserved.
#
# MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Barrier-wait and top-k reduce kernel for gfx1250 Stage2-fused MegaMoE."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.cco.device.flydsl as cco
from flydsl.expr import arith, const_expr, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import Int32, Int64, T

from aiter.ops.flydsl.kernels import communication_ops_ext as comm_ops
from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import workgroup_barrier

from . import combine as combine_standard
from .config import _WAVE_SIZE as WAVE

# Keep the existing import surface for the shared reduction and its sizing.
CHUNK_ELEMS = combine_standard.CHUNK_ELEMS
_make_combine_fused_reduce = combine_standard._make_combine_fused_reduce
combine_reduce_lds_bytes = combine_standard.combine_reduce_lds_bytes

COMBINE_LDS_BUDGET = 160 * 1024

# Sharded ticket layout in sync_state (1024 x i64 = 8 KiB, 128 B per shard):
#   +0 B    (idx 0):           b0_xdb_phase (init 1, touched only by Block 0)
#   +256 B  (idx 32):          shared_pub_phase (agent-release monotonic i64)
#   +384 B  (idx 48):          sh_cons_scalar (scalar consume counter when track_tickets=False)
#   +512 B  (idx 64):          local_xdb_ready (MTYPE_RW GL2 relay written by Block 0)
#   +1024 B (idx 128 + 16*s):  xdb_ticket[s],     s in 0..15
#   +4096 B (idx 512 + 16*s):  sh_cons_ticket[s], s in 0..15
#   +6144 B (idx 768 + 16*x):  xcd_nc_inv_ready[x], x in 0..7 (per-phys-XCD relay)
#   +7168 B (idx 896 + 16*x):  xcd_nc_inv_claim[x], x in 0..7 (per-phys-XCD leader claim)
SYNC_TICKET_SHIFT = 20
SYNC_TICKET_SPAN = 1 << SYNC_TICKET_SHIFT
SYNC_TICKET_LOG2_SHARDS = 4
SYNC_TICKET_SHARDS = 1 << SYNC_TICKET_LOG2_SHARDS
SYNC_OFF_B0_XDB_PHASE = 0
SYNC_OFF_SHARED_PUB = 256
SYNC_OFF_SH_CONS_SCALAR = 384
SYNC_OFF_LOCAL_XDB_READY = 512
SYNC_OFF_XDB_TICKETS = 1024
SYNC_OFF_SH_TICKETS = 4096
SYNC_OFF_XCD_READY = 6144
SYNC_OFF_XCD_CLAIM = 7168
SYNC_STATE_I64_WORDS = 1024
DIRECT_PERSISTENT_BLOCKS_RESERVED_PER_XCC = (
    1  # reserve >=1 512-thread slot on every XCC
)


# The cross-device xdb barrier is combine's own, not shared with dispatch's: it
# waits on monotonic per-rank phase slots, while dispatch gates on a grid-wide
# disp_bar count and then hands each peer its recv_num. Different state, so nothing
# to factor out.
def _make_combine_fused_sync(
    *,
    rank,
    npes,
    off_xdb_mem,
    wait_shared_flag=False,
    track_tickets=False,
    fast_sync=False,
    max_iters=0,
):
    """Stage A: wait until every peer's gemm2 P2P writes into comb_inp (and, when
    ``wait_shared_flag=True``, the local auxiliary stream's shared-expert output)
    land.

    Launch this before the reduce kernel; its retirement is stream-ordered, so
    the reduce needs no in-kernel fence, barrier, or block-completion atomic,
    and its grid stays unconstrained. When ``track_tickets=False`` (the default
    when single-kernel fusion is off), emits the minimal scalar counter path with
    zero sharded-ticket stores or atomics.

    When ``fast_sync=True`` (effective for ``npes <= WAVE``, ``wait_shared_flag=True``,
    and ``track_tickets=False``), folds the local ``SHARED_PUB`` poll onto lane
    ``tid == my_lsa_rank`` inside the same EXEC-masked ``spin_until_ge_i64`` loop
    for ``npes > 1`` (unslept ``SCOPE_SYS`` load; debug ``max_iters`` counts unslept
    iterations) and omits redundant in-kernel ``GLOBAL_INV`` / ``GLOBAL_WB`` fences
    because the subsequent reduce kernel's AQL dispatch header performs the acquire
    invalidation. Any single-kernel fusion without an AQL boundary between sync and
    reduce must keep an explicit in-kernel acquire.
    """

    sync_block_size = ((npes + WAVE - 1) // WAVE) * WAVE

    @flyc.kernel(known_block_size=[sync_block_size, 1, 1])
    def ep_combine_fused_sync(
        arena: Int64,
        addr_sync_state: Int64,
        my_lsa_rank: Int32,
    ):
        tid = fx.thread_idx.x
        if const_expr(
            fast_sync and npes <= WAVE and wait_shared_flag and not track_tickets
        ):
            if const_expr(npes > 1):
                win = cco.CachedWindow(arena)
                win_base = win.base
                win_stride = win.stride
                phase = comm_ops.load_i64_global_agent(
                    addr_sync_state + fx.Int64(SYNC_OFF_B0_XDB_PHASE)
                )
                is_self = tid == my_lsa_rank
                if (tid < npes) & (~is_self):
                    xdb_remote = (
                        win_base
                        + fx.Int64(tid) * win_stride
                        + fx.Int64(off_xdb_mem + rank * 8)
                    )
                    comm_ops.store_i64_global_system(xdb_remote, phase)
                if tid < npes:
                    sh_target = comm_ops.load_i64_global_agent(
                        addr_sync_state + fx.Int64(SYNC_OFF_SH_CONS_SCALAR)
                    ) + arith.constant(1, type=T.i64)
                    xdb_peer_slot = (
                        win_base
                        + fx.Int64(my_lsa_rank) * win_stride
                        + fx.Int64(off_xdb_mem)
                        + fx.Int64(tid) * 8
                    )
                    poll_addr = is_self.select(
                        addr_sync_state + fx.Int64(SYNC_OFF_SHARED_PUB),
                        xdb_peer_slot,
                    )
                    poll_target = is_self.select(sh_target, phase)
                    got = comm_ops.spin_until_ge_i64(
                        poll_addr, poll_target, max_iters=max_iters
                    )
                    if is_self & (got != poll_target):
                        comm_ops._device_trap()
                    if is_self:
                        comm_ops.store_i64_global_agent_monotonic(
                            addr_sync_state + fx.Int64(SYNC_OFF_SH_CONS_SCALAR),
                            sh_target,
                        )
                if tid == 0:
                    comm_ops.store_i64_global_agent_monotonic(
                        addr_sync_state + fx.Int64(SYNC_OFF_B0_XDB_PHASE),
                        phase + arith.constant(1, type=T.i64),
                    )
            else:
                if tid == 0:
                    sh_target = comm_ops.load_i64_global_agent(
                        addr_sync_state + fx.Int64(SYNC_OFF_SH_CONS_SCALAR)
                    ) + arith.constant(1, type=T.i64)
                    got_sh = comm_ops.spin_until_ge_i64_agent(
                        addr_sync_state + fx.Int64(SYNC_OFF_SHARED_PUB),
                        sh_target,
                        max_iters=max_iters,
                    )
                    if got_sh != sh_target:
                        comm_ops._device_trap()
                    comm_ops.store_i64_global_agent_monotonic(
                        addr_sync_state + fx.Int64(SYNC_OFF_SH_CONS_SCALAR),
                        sh_target,
                    )
        else:
            if const_expr(npes > 1):
                win = cco.CachedWindow(arena)
                win_base = win.base
                win_stride = win.stride
                phase = comm_ops.load_i64_global_agent(
                    addr_sync_state + fx.Int64(SYNC_OFF_B0_XDB_PHASE)
                )
                # Push this call's phase in parallel across peer lanes with system-scope
                # release so dirty NC scatter lines in GL2 are written back in one shot.
                if (tid < npes) & (tid != my_lsa_rank):
                    xdb_remote = (
                        win_base
                        + fx.Int64(tid) * win_stride
                        + fx.Int64(off_xdb_mem + rank * 8)
                    )
                    comm_ops.store_i64_global_system(xdb_remote, phase)
                if const_expr(track_tickets):
                    ticket_base = addr_sync_state + fx.Int64(SYNC_OFF_XDB_TICKETS)
                    if tid < SYNC_TICKET_SHARDS:
                        comm_ops.store_i64_global_agent_monotonic(
                            ticket_base + fx.Int64(tid) * fx.Int64(128),
                            phase << fx.Int64(SYNC_TICKET_SHIFT),
                        )
                if (tid < npes) & (tid != my_lsa_rank):
                    xdb_peer_slot = (
                        win_base
                        + fx.Int64(my_lsa_rank) * win_stride
                        + fx.Int64(off_xdb_mem)
                        + fx.Int64(tid) * 8
                    )
                    comm_ops.spin_until_ge_i64(
                        xdb_peer_slot, phase, max_iters=max_iters
                    )
                if tid == 0:
                    comm_ops.store_i64_global_agent_monotonic(
                        addr_sync_state + fx.Int64(SYNC_OFF_B0_XDB_PHASE),
                        phase + arith.constant(1, type=T.i64),
                    )
            if const_expr(wait_shared_flag):
                if const_expr(track_tickets):
                    if tid == 0:
                        old_sh = fx.Int64(
                            comm_ops.atomic_add_agent(
                                addr_sync_state + fx.Int64(SYNC_OFF_SH_TICKETS),
                                fx.Int64(SYNC_TICKET_SPAN),
                            )
                        )
                        sh_target = (
                            old_sh >> fx.Int64(SYNC_TICKET_SHIFT)
                        ) + arith.constant(1, type=T.i64)
                        got_sh = comm_ops.spin_until_ge_i64_agent(
                            addr_sync_state + fx.Int64(SYNC_OFF_SHARED_PUB),
                            sh_target,
                            max_iters=max_iters,
                        )
                        if got_sh != sh_target:
                            comm_ops._device_trap()
                        comm_ops.fence_agent_acquire()
                    if (tid >= 1) & (tid < SYNC_TICKET_SHARDS):
                        comm_ops.atomic_add_agent(
                            addr_sync_state
                            + fx.Int64(SYNC_OFF_SH_TICKETS)
                            + fx.Int64(tid) * fx.Int64(128),
                            fx.Int64(SYNC_TICKET_SPAN),
                        )
                else:
                    if tid == 0:
                        sh_target = comm_ops.load_i64_global_agent(
                            addr_sync_state + fx.Int64(SYNC_OFF_SH_CONS_SCALAR)
                        ) + arith.constant(1, type=T.i64)
                        got_sh = comm_ops.spin_until_ge_i64_agent(
                            addr_sync_state + fx.Int64(SYNC_OFF_SHARED_PUB),
                            sh_target,
                            max_iters=max_iters,
                        )
                        if got_sh != sh_target:
                            comm_ops._device_trap()
                        comm_ops.fence_agent_acquire()
                        comm_ops.store_i64_global_agent_release(
                            addr_sync_state + fx.Int64(SYNC_OFF_SH_CONS_SCALAR),
                            sh_target,
                        )

    default_stream = fx.Stream(None)

    @flyc.jit
    def run(
        arena: Int64,
        addr_sync_state: Int64,
        my_lsa_rank: Int32,
        stream=default_stream,
    ):
        ep_combine_fused_sync(arena, addr_sync_state, my_lsa_rank).launch(
            grid=(1, 1, 1),
            block=[sync_block_size, 1, 1],
            stream=stream,
        )

    return run


def _make_shared_ready_publish():
    """Publish shared-expert completion on the single auxiliary stream via an
    agent-release monotonic i64 flag, avoiding a HIP-Graph cross-stream
    ``BARRIER_AND`` event stall on the critical routed stream."""

    @flyc.kernel(known_block_size=[WAVE, 1, 1])
    def ep_shared_ready_publish(addr_sync_state: Int64):
        if fx.thread_idx.x == 0:
            pub_addr = addr_sync_state + fx.Int64(SYNC_OFF_SHARED_PUB)
            ph = comm_ops.load_i64_global_agent(pub_addr) + arith.constant(
                1, type=T.i64
            )
            comm_ops.store_i64_global_agent_release(pub_addr, ph)

    default_stream = fx.Stream(None)

    @flyc.jit
    def run(addr_sync_state: Int64, stream=default_stream):
        ep_shared_ready_publish(addr_sync_state).launch(
            grid=(1, 1, 1),
            block=[WAVE, 1, 1],
            stream=stream,
        )

    return run


# The bf16-wire reduce's lane tile: 8 bf16 (one b128) per lane and slot, 512 lanes
# a block. A wave covers 256 contiguous elements of one slot row per load.
DIRECT_ELEMS_PER_LANE = 8
DIRECT_BLOCK_THREADS = 512
DIRECT_ADAPTIVE_WIDTHS = (64, 128, 256, DIRECT_BLOCK_THREADS)
# Cluster-row caps for unslept fast sync: 1536 ceiling outside Phase-2 decode,
# and 512 (<= 128 tokens/rank on EP4) under Phase-2 decode so M >= 144 avoids
# unslept combine spin regressions (+78 us/40L measured at M=192).
FAST_SYNC_MAX_EFF_RECV = 1536
FAST_SYNC_DECODE_MAX_EFF_RECV = 512


def combine_direct_block_threads(hidden_dim, token_count, cu_num=256):
    """Adaptive whole-wave block width in (64, 128, 256, 512) to balance waves across CUs."""
    lanes = max(int(token_count), 1) * (hidden_dim // DIRECT_ELEMS_PER_LANE)
    cu = max(1, int(cu_num))
    if (lanes + DIRECT_BLOCK_THREADS - 1) // DIRECT_BLOCK_THREADS >= 2 * cu:
        return DIRECT_BLOCK_THREADS
    if (lanes + 63) // 64 <= 5 * cu:
        return 64
    if (lanes + 127) // 128 <= 4 * cu:
        return 128
    return 256


def combine_direct_reduce_blocks(
    hidden_dim, token_count, block_threads=DIRECT_BLOCK_THREADS
):
    """Grid of ``_make_combine_direct_reduce`` for ``token_count`` tokens (>= 1)."""
    lanes = max(int(token_count), 1) * (hidden_dim // DIRECT_ELEMS_PER_LANE)
    return (lanes + block_threads - 1) // block_threads


def _make_combine_direct_reduce(
    *,
    experts_per_token,
    hidden_dim,
    slot_stride_nbytes,
    add_shared=False,
    block_threads=DIRECT_BLOCK_THREADS,
):
    """Stage B for the bf16 wire without the LDS round trip.

    The same per-token topk sum as ``_make_combine_fused_reduce`` on the bf16
    wire (and, with ``add_shared``, the same shared-expert add), element for
    element in the same order: an f32 zero, plus each slot k = 0..topk-1 in
    turn, rounded to bf16, then ``bf16(f32(that) + f32(shared))``. So the two
    are bit-identical.

    Each lane owns 8 consecutive elements of one token: it loads them from all
    topk slots and the shared row straight into registers, sums, and stores
    one b128. No LDS, no barriers, no TDM descriptors, and one lane slot per
    element group instead of a persistent tile loop -- the grid is sized to
    the token count. The slot rows are read once, so their loads are marked
    non-temporal; the output is read again by the next op, so its store is not.
    """
    topk = experts_per_token
    EPL = DIRECT_ELEMS_PER_LANE
    lanes = int(block_threads)
    lanes_per_tok = hidden_dim // EPL
    if hidden_dim % EPL:
        raise ValueError(f"hidden_dim must be a multiple of {EPL}")
    if slot_stride_nbytes % 16:
        raise ValueError("the slot stride must keep each lane's b128 aligned")
    stride_e = slot_stride_nbytes // 2

    @flyc.kernel(known_block_size=[lanes, 1, 1])
    def ep_combine_fused(
        addr_comb_inp: Int64,
        addr_out: Int64,
        cur_rank_num_token: Int32,
        addr_shared: Int64,
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        i16_global = fx.PointerType.get(
            elem_ty=fx.Int16.ir_type,
            address_space=fx.AddressSpace.Global,
            alignment=16,
        )
        inp_iter = fx.inttoptr(i16_global, addr_comb_inp)
        out_iter = fx.inttoptr(i16_global, addr_out)
        sh_iter = fx.inttoptr(i16_global, addr_shared) if add_shared else None
        g = bid * lanes + tid
        tok = g // lanes_per_tok
        e0 = (g % lanes_per_tok) * EPL
        if tok < cur_rank_num_token:
            in_off = fx.Int64(tok) * fx.Int64(topk * stride_e) + fx.Int64(e0)
            row_off = fx.Int64(tok) * fx.Int64(hidden_dim) + fx.Int64(e0)
            # All loads first, so a lane has topk (+1) b128 in flight at once.
            raws = [
                fx.Vector(
                    fx.generic_load(
                        fx.add_offset(inp_iter, in_off + k * stride_e),
                        count=8,
                        nontemporal=True,
                    )
                )
                for k in range_constexpr(topk)
            ]
            if const_expr(add_shared):
                sh = fx.Vector(
                    fx.generic_load(
                        fx.add_offset(sh_iter, row_off), count=8, nontemporal=True
                    )
                )
            acc = fx.full(8, 0.0, fx.Float32)
            for k in range_constexpr(topk):
                acc = acc + raws[k].bitcast(fx.BFloat16).to(fx.Float32)
            res = acc.to(fx.BFloat16)
            if const_expr(add_shared):
                res = (res.to(fx.Float32) + sh.bitcast(fx.BFloat16).to(fx.Float32)).to(
                    fx.BFloat16
                )
            fx.ptr_store(
                res.bitcast(fx.Int16).ir_value(), fx.add_offset(out_iter, row_off)
            )

    default_stream = fx.Stream(None)

    @flyc.jit
    def run(
        addr_comb_inp: Int64,
        addr_out: Int64,
        cur_rank_num_token: Int32,
        addr_shared: Int64,
        n_blocks: Int32,
        stream=default_stream,
    ):
        ep_combine_fused(
            addr_comb_inp,
            addr_out,
            cur_rank_num_token,
            addr_shared,
        ).launch(
            grid=(n_blocks, 1, 1),
            block=[lanes, 1, 1],
            stream=stream,
        )

    return run


def _make_combine_direct_reduce_t2a(
    *,
    experts_per_token,
    hidden_dim,
    slot_stride_nbytes,
    add_shared=False,
    block_threads=DIRECT_BLOCK_THREADS,
    ep_mode=1,
):
    """BF16 direct top-k reduce fused with critical-path mHC settle (ep_mode=1)
    or collapse (ep_mode=2), bit-identical (0-ULP) to ``aiter.mhc_post`` and
    ``aiter.mhc_post_reduce``."""
    topk = experts_per_token
    EPL = DIRECT_ELEMS_PER_LANE
    lanes = int(block_threads)
    lanes_per_tok = hidden_dim // EPL
    if hidden_dim % EPL:
        raise ValueError(f"hidden_dim must be a multiple of {EPL}")
    if slot_stride_nbytes % 16:
        raise ValueError("the slot stride must keep each lane's b128 aligned")
    if ep_mode not in (1, 2):
        raise ValueError(f"ep_mode must be 1 (settle) or 2 (collapse), got {ep_mode}")
    stride_e = slot_stride_nbytes // 2
    hc_mult = 4

    @flyc.kernel(known_block_size=[lanes, 1, 1])
    def ep_combine_fused_t2a(
        addr_comb_inp: Int64,
        addr_out: Int64,
        cur_rank_num_token: Int32,
        addr_shared: Int64,
        addr_residual: Int64,
        addr_post_mix: Int64,
        addr_comb_mix: Int64,
        addr_pre_mix: Int64,
    ):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        i16_global = fx.PointerType.get(
            elem_ty=fx.Int16.ir_type,
            address_space=fx.AddressSpace.Global,
            alignment=16,
        )
        f32_global = fx.PointerType.get(
            elem_ty=fx.Float32.ir_type,
            address_space=fx.AddressSpace.Global,
            alignment=16,
        )
        inp_iter = fx.inttoptr(i16_global, addr_comb_inp)
        out_iter = fx.inttoptr(i16_global, addr_out)
        sh_iter = fx.inttoptr(i16_global, addr_shared) if add_shared else None
        res_iter = fx.inttoptr(i16_global, addr_residual)
        pm_iter = fx.inttoptr(f32_global, addr_post_mix)
        cm_iter = fx.inttoptr(f32_global, addr_comb_mix)
        prm_iter = fx.inttoptr(f32_global, addr_pre_mix) if ep_mode == 2 else None

        g = bid * lanes + tid
        tok = g // lanes_per_tok
        e0 = (g % lanes_per_tok) * EPL
        if tok < cur_rank_num_token:
            in_off = fx.Int64(tok) * fx.Int64(topk * stride_e) + fx.Int64(e0)
            row_off = fx.Int64(tok) * fx.Int64(hidden_dim) + fx.Int64(e0)
            raws = [
                fx.Vector(
                    fx.generic_load(
                        fx.add_offset(inp_iter, in_off + k * stride_e),
                        count=8,
                        nontemporal=True,
                    )
                )
                for k in range_constexpr(topk)
            ]
            if const_expr(add_shared):
                sh = fx.Vector(
                    fx.generic_load(
                        fx.add_offset(sh_iter, row_off), count=8, nontemporal=True
                    )
                )
            res_raws = [
                fx.Vector(
                    fx.generic_load(
                        fx.add_offset(
                            res_iter,
                            (fx.Int64(tok) * fx.Int64(hc_mult) + fx.Int64(h))
                            * fx.Int64(hidden_dim)
                            + fx.Int64(e0),
                        ),
                        count=8,
                        nontemporal=True,
                    )
                )
                for h in range_constexpr(hc_mult)
            ]
            pm_vec = fx.Vector(
                fx.generic_load(
                    fx.add_offset(pm_iter, fx.Int64(tok) * fx.Int64(hc_mult)),
                    count=4,
                )
            )
            cm_vecs = [
                fx.Vector(
                    fx.generic_load(
                        fx.add_offset(
                            cm_iter,
                            fx.Int64(tok) * fx.Int64(hc_mult * hc_mult)
                            + fx.Int64(h * hc_mult),
                        ),
                        count=4,
                    )
                )
                for h in range_constexpr(hc_mult)
            ]
            if const_expr(ep_mode == 2):
                pre_vec = fx.Vector(
                    fx.generic_load(
                        fx.add_offset(prm_iter, fx.Int64(tok) * fx.Int64(hc_mult)),
                        count=4,
                    )
                )

            acc = fx.full(8, 0.0, fx.Float32)
            for k in range_constexpr(topk):
                acc = acc + raws[k].bitcast(fx.BFloat16).to(fx.Float32)
            res = acc.to(fx.BFloat16)
            if const_expr(add_shared):
                res = (res.to(fx.Float32) + sh.bitcast(fx.BFloat16).to(fx.Float32)).to(
                    fx.BFloat16
                )

            xf = res.to(fx.Float32)
            rf = [
                res_raws[h].bitcast(fx.BFloat16).to(fx.Float32)
                for h in range_constexpr(hc_mult)
            ]
            if const_expr(ep_mode == 2):
                c_acc = fx.full(8, 0.0, fx.Float32)

            for w in range_constexpr(hc_mult):
                pm_w = fx.full(8, pm_vec[w], fx.Float32)
                cm_0w = fx.full(8, cm_vecs[0][w], fx.Float32)
                v_w = fmath.fma(xf, pm_w, rf[0] * cm_0w)
                for h in range_constexpr(1, hc_mult):
                    cm_hw = fx.full(8, cm_vecs[h][w], fx.Float32)
                    v_w = fmath.fma(rf[h], cm_hw, v_w)
                s_bf16 = v_w.to(fx.BFloat16)
                if const_expr(ep_mode == 1):
                    out_w_off = (
                        fx.Int64(tok) * fx.Int64(hc_mult) + fx.Int64(w)
                    ) * fx.Int64(hidden_dim) + fx.Int64(e0)
                    fx.ptr_store(
                        s_bf16.bitcast(fx.Int16).ir_value(),
                        fx.add_offset(out_iter, out_w_off),
                    )
                else:
                    pre_w = fx.full(8, pre_vec[w], fx.Float32)
                    prod_w = pre_w * s_bf16.to(fx.Float32)
                    c_acc = c_acc + prod_w

            if const_expr(ep_mode == 2):
                c_out = c_acc.to(fx.BFloat16)
                fx.ptr_store(
                    c_out.bitcast(fx.Int16).ir_value(),
                    fx.add_offset(out_iter, row_off),
                )

    default_stream = fx.Stream(None)

    @flyc.jit
    def run(
        addr_comb_inp: Int64,
        addr_out: Int64,
        cur_rank_num_token: Int32,
        addr_shared: Int64,
        addr_residual: Int64,
        addr_post_mix: Int64,
        addr_comb_mix: Int64,
        addr_pre_mix: Int64,
        n_blocks: Int32,
        stream=default_stream,
    ):
        ep_combine_fused_t2a(
            addr_comb_inp,
            addr_out,
            cur_rank_num_token,
            addr_shared,
            addr_residual,
            addr_post_mix,
            addr_comb_mix,
            addr_pre_mix,
        ).launch(
            grid=(n_blocks, 1, 1),
            block=[lanes, 1, 1],
            stream=stream,
        )

    return run


def _make_combine_direct_fused_sync_reduce(
    *,
    rank,
    npes,
    off_xdb_mem,
    experts_per_token,
    hidden_dim,
    slot_stride_nbytes,
    add_shared=False,
    wait_shared_flag=False,
    max_iters=0,
):
    """Single-kernel persistent sharded-ticket sync + BF16 direct topk reduce.

    Eliminates the separate ``ep_combine_fused_sync`` launch boundary while
    capping ``n_blocks`` below full CU occupancy so the auxiliary shared-expert
    stream always retains resident CU slots. Block 0 (dispatched first in
    ascending block order) performs the parallel cross-rank ``xdb`` push/poll
    and relays completion into ``MTYPE_RW`` GL2 ``local_xdb_ready``; each
    shard ``0..15`` advances by ``SYNC_TICKET_SPAN`` per call (supporting
    ``cnt_s <= SYNC_TICKET_SPAN``), matching ``_make_combine_fused_sync`` so
    both modes can interleave on one instance.
    """
    topk = experts_per_token
    EPL = DIRECT_ELEMS_PER_LANE
    lanes = DIRECT_BLOCK_THREADS
    lanes_per_tok = hidden_dim // EPL
    if hidden_dim % EPL:
        raise ValueError(f"hidden_dim must be a multiple of {EPL}")
    if slot_stride_nbytes % 16:
        raise ValueError("the slot stride must keep each lane's b128 aligned")
    stride_e = slot_stride_nbytes // 2

    @flyc.kernel(known_block_size=[lanes, 1, 1])
    def ep_combine_fused_1k(
        arena: Int64,
        addr_sync_state: Int64,
        my_lsa_rank: Int32,
        addr_comb_inp: Int64,
        addr_out: Int64,
        cur_rank_num_token: Int32,
        addr_shared: Int64,
        n_blocks: Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        wave_id = comm_ops.wave_uniform_i32(tid >> 5)
        shard = bid & fx.Int32(SYNC_TICKET_SHARDS - 1)
        i16_global = fx.PointerType.get(
            elem_ty=fx.Int16.ir_type,
            address_space=fx.AddressSpace.Global,
            alignment=16,
        )
        inp_iter = fx.inttoptr(i16_global, addr_comb_inp)
        out_iter = fx.inttoptr(i16_global, addr_out)
        sh_iter = fx.inttoptr(i16_global, addr_shared) if add_shared else None

        if const_expr(npes > 1):
            if bid == 0:
                if wave_id == 0:
                    phase = comm_ops.load_i64_global_agent(
                        addr_sync_state + fx.Int64(SYNC_OFF_B0_XDB_PHASE)
                    )
                    if tid < npes:
                        win = cco.CachedWindow(arena)
                        win_base = win.base
                        win_stride = win.stride
                        if tid != my_lsa_rank:
                            xdb_remote = (
                                win_base
                                + fx.Int64(tid) * win_stride
                                + fx.Int64(off_xdb_mem + rank * 8)
                            )
                            comm_ops.store_i64_global_system(xdb_remote, phase)
                        if tid != my_lsa_rank:
                            xdb_peer_slot = (
                                win_base
                                + fx.Int64(my_lsa_rank) * win_stride
                                + fx.Int64(off_xdb_mem)
                                + fx.Int64(tid) * 8
                            )
                            comm_ops.spin_until_ge_i64(
                                xdb_peer_slot, phase, max_iters=max_iters
                            )
                    if tid == 0:
                        cnt_0 = ((n_blocks - 1) >> SYNC_TICKET_LOG2_SHARDS) + 1
                        comm_ops.atomic_add_agent(
                            addr_sync_state + fx.Int64(SYNC_OFF_XDB_TICKETS),
                            fx.Int64(SYNC_TICKET_SPAN + 1) - fx.Int64(cnt_0),
                        )
                    if (tid >= n_blocks) & (tid < SYNC_TICKET_SHARDS):
                        comm_ops.atomic_add_agent(
                            addr_sync_state
                            + fx.Int64(SYNC_OFF_XDB_TICKETS)
                            + fx.Int64(tid) * fx.Int64(128),
                            fx.Int64(SYNC_TICKET_SPAN),
                        )
                    # All peer lanes in wave 0 have converged past spin_until_ge_i64;
                    # invalidate Block 0's physical XCD GL2 NC lines before relay.
                    comm_ops.fence_system_acquire()
                    if tid == 0:
                        comm_ops.store_i64_global_agent_monotonic(
                            addr_sync_state + fx.Int64(SYNC_OFF_B0_XDB_PHASE),
                            phase + arith.constant(1, type=T.i64),
                        )
                        comm_ops.store_i64_global_agent_monotonic(
                            addr_sync_state + fx.Int64(SYNC_OFF_LOCAL_XDB_READY),
                            phase,
                        )
            else:
                if wave_id == 0:
                    phys_xcd = comm_ops.hw_phys_xcc_id_gfx1250()
                    xcd_ready_slot = (
                        addr_sync_state
                        + fx.Int64(SYNC_OFF_XCD_READY)
                        + fx.Int64(phys_xcd) * fx.Int64(128)
                    )
                    xcd_claim_slot = (
                        addr_sync_state
                        + fx.Int64(SYNC_OFF_XCD_CLAIM)
                        + fx.Int64(phys_xcd) * fx.Int64(128)
                    )
                    cnt_s = ((n_blocks - 1 - shard) >> SYNC_TICKET_LOG2_SHARDS) + 1
                    xdb_delta = (bid < SYNC_TICKET_SHARDS).select(
                        fx.Int64(SYNC_TICKET_SPAN + 1) - fx.Int64(cnt_s),
                        fx.Int64(1),
                    )
                    is_xcd_leader_lane = fx.Int32(0)
                    req_lane = fx.Int64(0)
                    if tid == 0:
                        old_xdb = fx.Int64(
                            comm_ops.atomic_add_agent(
                                addr_sync_state
                                + fx.Int64(SYNC_OFF_XDB_TICKETS)
                                + fx.Int64(shard) * fx.Int64(128),
                                xdb_delta,
                            )
                        )
                        req_lane = (
                            old_xdb >> fx.Int64(SYNC_TICKET_SHIFT)
                        ) + arith.constant(1, type=T.i64)
                        prev_claim = fx.Int64(
                            comm_ops.atomic_max_agent(xcd_claim_slot, req_lane)
                        )
                        is_xcd_leader_lane = (prev_claim < req_lane).select(
                            fx.Int32(1), fx.Int32(0)
                        )
                    is_xcd_leader = comm_ops.wave_uniform_i32(is_xcd_leader_lane)
                    req_phase = fx.Int64(comm_ops.wave_uniform_i64(req_lane))
                    # Elect at most ONE leader block on each active physical XCD
                    # (via MSG_RTN_GET_HW_ID + atomic_max) to wait on Block 0's
                    # xdb relay, issue fence_system_acquire() on this physical
                    # XCD, and publish XCD_READY[phys_xcd]; remaining blocks on
                    # this physical XCD skip GLOBAL_INV via scalar s_cbranch.
                    if is_xcd_leader != 0:
                        if tid == 0:
                            comm_ops.spin_until_ge_i64_agent(
                                addr_sync_state + fx.Int64(SYNC_OFF_LOCAL_XDB_READY),
                                req_phase,
                                max_iters=max_iters,
                            )
                        comm_ops.fence_system_acquire()
                        if tid == 0:
                            comm_ops.store_i64_global_agent_monotonic(
                                xcd_ready_slot, req_phase
                            )
                    else:
                        if tid == 0:
                            comm_ops.spin_until_ge_i64_agent(
                                xcd_ready_slot,
                                req_phase,
                                max_iters=max_iters,
                            )
        if const_expr(wait_shared_flag):
            # Wave zero handles the shared producer and any unassigned shards.
            shared_leader = wave_id == 0
            if shared_leader:
                if tid == 0:
                    cnt_sh = ((n_blocks - 1 - shard) >> SYNC_TICKET_LOG2_SHARDS) + 1
                    sh_delta = (bid < SYNC_TICKET_SHARDS).select(
                        fx.Int64(SYNC_TICKET_SPAN + 1) - fx.Int64(cnt_sh),
                        fx.Int64(1),
                    )
                    old_sh = fx.Int64(
                        comm_ops.atomic_add_agent(
                            addr_sync_state
                            + fx.Int64(SYNC_OFF_SH_TICKETS)
                            + fx.Int64(shard) * fx.Int64(128),
                            sh_delta,
                        )
                    )
                    sh_target = (
                        old_sh >> fx.Int64(SYNC_TICKET_SHIFT)
                    ) + arith.constant(1, type=T.i64)
                    got_sh = comm_ops.spin_until_ge_i64_agent(
                        addr_sync_state + fx.Int64(SYNC_OFF_SHARED_PUB),
                        sh_target,
                        max_iters=max_iters,
                    )
                    if got_sh != sh_target:
                        comm_ops._device_trap()
                if (bid == 0) & (tid >= n_blocks) & (tid < SYNC_TICKET_SHARDS):
                    comm_ops.atomic_add_agent(
                        addr_sync_state
                        + fx.Int64(SYNC_OFF_SH_TICKETS)
                        + fx.Int64(tid) * fx.Int64(128),
                        fx.Int64(SYNC_TICKET_SPAN),
                    )
        if const_expr(npes > 1 or wait_shared_flag):
            # Scalar wave_id == 0 emits s_cbranch so waves 1..15 jump over
            # GLOBAL_INV (which is not masked by EXEC == 0 on gfx1250);
            # global_inv scope:SCOPE_SE + s_wait_loadcnt 0 invalidates this
            # WGP's vector cache and waits for completion before s_barrier.
            if wave_id == 0:
                comm_ops.invalidate_wgp_gfx1250()
            workgroup_barrier()

        total_lanes = cur_rank_num_token * fx.Int32(lanes_per_tok)
        grid_stride = n_blocks * fx.Int32(lanes)
        g = bid * fx.Int32(lanes) + tid
        while g < total_lanes:
            tok = g // fx.Int32(lanes_per_tok)
            e0 = (g % fx.Int32(lanes_per_tok)) * fx.Int32(EPL)
            in_off = fx.Int64(tok) * fx.Int64(topk * stride_e) + fx.Int64(e0)
            row_off = fx.Int64(tok) * fx.Int64(hidden_dim) + fx.Int64(e0)
            raws = [
                fx.Vector(
                    fx.generic_load(
                        fx.add_offset(inp_iter, in_off + k * stride_e),
                        count=8,
                        nontemporal=True,
                    )
                )
                for k in range_constexpr(topk)
            ]
            if const_expr(add_shared):
                sh = fx.Vector(
                    fx.generic_load(
                        fx.add_offset(sh_iter, row_off),
                        count=8,
                        nontemporal=True,
                    )
                )
            acc = fx.full(8, 0.0, fx.Float32)
            for k in range_constexpr(topk):
                acc = acc + raws[k].bitcast(fx.BFloat16).to(fx.Float32)
            res = acc.to(fx.BFloat16)
            if const_expr(add_shared):
                res = (res.to(fx.Float32) + sh.bitcast(fx.BFloat16).to(fx.Float32)).to(
                    fx.BFloat16
                )
            fx.ptr_store(
                res.bitcast(fx.Int16).ir_value(), fx.add_offset(out_iter, row_off)
            )
            g = g + grid_stride

    default_stream = fx.Stream(None)

    @flyc.jit
    def run(
        arena: Int64,
        addr_sync_state: Int64,
        my_lsa_rank: Int32,
        addr_comb_inp: Int64,
        addr_out: Int64,
        cur_rank_num_token: Int32,
        addr_shared: Int64,
        n_blocks: Int32,
        stream=default_stream,
    ):
        ep_combine_fused_1k(
            arena,
            addr_sync_state,
            my_lsa_rank,
            addr_comb_inp,
            addr_out,
            cur_rank_num_token,
            addr_shared,
            n_blocks,
        ).launch(
            grid=(n_blocks, 1, 1),
            block=[lanes, 1, 1],
            stream=stream,
        )

    return run


# The owning stage caches these launchers. A process-wide cache would share
# tensor_shim's device-bound compiled handle across different GPU instances.
def _make_combine_direct_fused_sync_reduce_v2(
    *,
    rank,
    npes,
    off_xdb_mem,
    experts_per_token,
    hidden_dim,
    slot_stride_nbytes,
    add_shared=False,
    wait_shared_flag=False,
    block_threads=DIRECT_BLOCK_THREADS,
    ep_mode=0,
    max_iters=0,
):
    """Adaptive-width sharded-ticket sync + BF16 direct top-k reduce (+ optional mHC t2a).

    Fixes the occupancy and epilogue bottlenecks in ``ep_combine_fused_1k``:
      1. Supports adaptive ``block_threads`` in ``(64, 128, 256, 512)`` so small
         decode batches (e.g. ``m = 48, 80, 96, 192``) distribute across all 128
         WGPs / 8 XCDs instead of starving at ``block_threads = 512``, while
         preserving the persistent CU slot reservation at ``block_threads = 512``.
      2. Keeps per-block ``invalidate_wgp_gfx1250()`` (``global_inv scope:SCOPE_SE``)
         before ``workgroup_barrier()`` so multi-layer HIP Graph replay never hits
         stale ``comb_inp`` WGP cache lines when AQL inter-node headers are elided,
         and keeps polite ``s_sleep(1)`` on local GL2 relay spins so waiting blocks
         do not contend on GL2 during peer GEMM2 P2P scatters.
      3. Fuses critical-path mHC settle (``ep_mode=1``) and collapse (``ep_mode=2``)
         with strict 0-ULP equivalence to ``_make_combine_direct_reduce_t2a``.
    """
    topk = int(experts_per_token)
    EPL = DIRECT_ELEMS_PER_LANE
    lanes = int(block_threads)
    lanes_per_tok = hidden_dim // EPL
    if hidden_dim % EPL:
        raise ValueError(f"hidden_dim must be a multiple of {EPL}")
    if slot_stride_nbytes % 16:
        raise ValueError("the slot stride must keep each lane's b128 aligned")
    if lanes not in DIRECT_ADAPTIVE_WIDTHS:
        raise ValueError(
            f"block_threads must be in {DIRECT_ADAPTIVE_WIDTHS}, got {lanes}"
        )
    if ep_mode not in (0, 1, 2):
        raise ValueError(f"ep_mode must be 0, 1, or 2, got {ep_mode}")
    stride_e = slot_stride_nbytes // 2
    hc_mult = 4

    @flyc.kernel(known_block_size=[lanes, 1, 1])
    def ep_combine_fused_v2(
        arena: Int64,
        addr_sync_state: Int64,
        my_lsa_rank: Int32,
        addr_comb_inp: Int64,
        addr_out: Int64,
        cur_rank_num_token: Int32,
        addr_shared: Int64,
        addr_residual: Int64,
        addr_post_mix: Int64,
        addr_comb_mix: Int64,
        addr_pre_mix: Int64,
        n_blocks: Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        bid = fx.Int32(fx.block_idx.x)
        wave_id = comm_ops.wave_uniform_i32(tid >> 5)
        shard = bid & fx.Int32(SYNC_TICKET_SHARDS - 1)
        i16_global = fx.PointerType.get(
            elem_ty=fx.Int16.ir_type,
            address_space=fx.AddressSpace.Global,
            alignment=16,
        )
        f32_global = fx.PointerType.get(
            elem_ty=fx.Float32.ir_type,
            address_space=fx.AddressSpace.Global,
            alignment=16,
        )
        inp_iter = fx.inttoptr(i16_global, addr_comb_inp)
        out_iter = fx.inttoptr(i16_global, addr_out)
        sh_iter = fx.inttoptr(i16_global, addr_shared) if add_shared else None
        res_iter = fx.inttoptr(i16_global, addr_residual) if ep_mode != 0 else None
        pm_iter = fx.inttoptr(f32_global, addr_post_mix) if ep_mode != 0 else None
        cm_iter = fx.inttoptr(f32_global, addr_comb_mix) if ep_mode != 0 else None
        prm_iter = fx.inttoptr(f32_global, addr_pre_mix) if ep_mode == 2 else None

        if const_expr(npes > 1):
            if bid == 0:
                if wave_id == 0:
                    phase = comm_ops.load_i64_global_agent(
                        addr_sync_state + fx.Int64(SYNC_OFF_B0_XDB_PHASE)
                    )
                    if tid < npes:
                        win = cco.CachedWindow(arena)
                        win_base = win.base
                        win_stride = win.stride
                        if tid != my_lsa_rank:
                            xdb_remote = (
                                win_base
                                + fx.Int64(tid) * win_stride
                                + fx.Int64(off_xdb_mem + rank * 8)
                            )
                            comm_ops.store_i64_global_system(xdb_remote, phase)
                        if tid != my_lsa_rank:
                            xdb_peer_slot = (
                                win_base
                                + fx.Int64(my_lsa_rank) * win_stride
                                + fx.Int64(off_xdb_mem)
                                + fx.Int64(tid) * 8
                            )
                            comm_ops.spin_until_ge_i64(
                                xdb_peer_slot, phase, max_iters=max_iters
                            )
                    if tid == 0:
                        cnt_0 = ((n_blocks - 1) >> SYNC_TICKET_LOG2_SHARDS) + 1
                        comm_ops.atomic_add_agent(
                            addr_sync_state + fx.Int64(SYNC_OFF_XDB_TICKETS),
                            fx.Int64(SYNC_TICKET_SPAN + 1) - fx.Int64(cnt_0),
                        )
                    if (tid >= n_blocks) & (tid < SYNC_TICKET_SHARDS):
                        comm_ops.atomic_add_agent(
                            addr_sync_state
                            + fx.Int64(SYNC_OFF_XDB_TICKETS)
                            + fx.Int64(tid) * fx.Int64(128),
                            fx.Int64(SYNC_TICKET_SPAN),
                        )
                    comm_ops.fence_system_acquire()
                    if tid == 0:
                        comm_ops.store_i64_global_agent_monotonic(
                            addr_sync_state + fx.Int64(SYNC_OFF_B0_XDB_PHASE),
                            phase + arith.constant(1, type=T.i64),
                        )
                        comm_ops.store_i64_global_agent_monotonic(
                            addr_sync_state + fx.Int64(SYNC_OFF_LOCAL_XDB_READY),
                            phase,
                        )
            else:
                if wave_id == 0:
                    phys_xcd = comm_ops.hw_phys_xcc_id_gfx1250()
                    xcd_ready_slot = (
                        addr_sync_state
                        + fx.Int64(SYNC_OFF_XCD_READY)
                        + fx.Int64(phys_xcd) * fx.Int64(128)
                    )
                    xcd_claim_slot = (
                        addr_sync_state
                        + fx.Int64(SYNC_OFF_XCD_CLAIM)
                        + fx.Int64(phys_xcd) * fx.Int64(128)
                    )
                    cnt_s = ((n_blocks - 1 - shard) >> SYNC_TICKET_LOG2_SHARDS) + 1
                    xdb_delta = (bid < SYNC_TICKET_SHARDS).select(
                        fx.Int64(SYNC_TICKET_SPAN + 1) - fx.Int64(cnt_s),
                        fx.Int64(1),
                    )
                    is_xcd_leader_lane = fx.Int32(0)
                    req_lane = fx.Int64(0)
                    if tid == 0:
                        old_xdb = fx.Int64(
                            comm_ops.atomic_add_agent(
                                addr_sync_state
                                + fx.Int64(SYNC_OFF_XDB_TICKETS)
                                + fx.Int64(shard) * fx.Int64(128),
                                xdb_delta,
                            )
                        )
                        req_lane = (
                            old_xdb >> fx.Int64(SYNC_TICKET_SHIFT)
                        ) + arith.constant(1, type=T.i64)
                        prev_claim = fx.Int64(
                            comm_ops.atomic_max_agent(xcd_claim_slot, req_lane)
                        )
                        is_xcd_leader_lane = (prev_claim < req_lane).select(
                            fx.Int32(1), fx.Int32(0)
                        )
                    is_xcd_leader = comm_ops.wave_uniform_i32(is_xcd_leader_lane)
                    req_phase = fx.Int64(comm_ops.wave_uniform_i64(req_lane))
                    if is_xcd_leader != 0:
                        if tid == 0:
                            comm_ops.spin_until_ge_i64_agent(
                                addr_sync_state + fx.Int64(SYNC_OFF_LOCAL_XDB_READY),
                                req_phase,
                                max_iters=max_iters,
                            )
                        comm_ops.fence_system_acquire()
                        if tid == 0:
                            comm_ops.store_i64_global_agent_monotonic(
                                xcd_ready_slot, req_phase
                            )
                    else:
                        if tid == 0:
                            comm_ops.spin_until_ge_i64_agent(
                                xcd_ready_slot,
                                req_phase,
                                max_iters=max_iters,
                            )
        if const_expr(wait_shared_flag):
            # Wave zero handles the shared producer and any unassigned shards.
            shared_leader = wave_id == 0
            if shared_leader:
                if tid == 0:
                    cnt_sh = ((n_blocks - 1 - shard) >> SYNC_TICKET_LOG2_SHARDS) + 1
                    sh_delta = (bid < SYNC_TICKET_SHARDS).select(
                        fx.Int64(SYNC_TICKET_SPAN + 1) - fx.Int64(cnt_sh),
                        fx.Int64(1),
                    )
                    old_sh = fx.Int64(
                        comm_ops.atomic_add_agent(
                            addr_sync_state
                            + fx.Int64(SYNC_OFF_SH_TICKETS)
                            + fx.Int64(shard) * fx.Int64(128),
                            sh_delta,
                        )
                    )
                    sh_target = (
                        old_sh >> fx.Int64(SYNC_TICKET_SHIFT)
                    ) + arith.constant(1, type=T.i64)
                    got_sh = comm_ops.spin_until_ge_i64_agent(
                        addr_sync_state + fx.Int64(SYNC_OFF_SHARED_PUB),
                        sh_target,
                        max_iters=max_iters,
                    )
                    if got_sh != sh_target:
                        comm_ops._device_trap()
                if (bid == 0) & (tid >= n_blocks) & (tid < SYNC_TICKET_SHARDS):
                    comm_ops.atomic_add_agent(
                        addr_sync_state
                        + fx.Int64(SYNC_OFF_SH_TICKETS)
                        + fx.Int64(tid) * fx.Int64(128),
                        fx.Int64(SYNC_TICKET_SPAN),
                    )
        if const_expr(npes > 1 or wait_shared_flag):
            if wave_id == 0:
                comm_ops.invalidate_wgp_gfx1250()
            workgroup_barrier()

        total_lanes = cur_rank_num_token * fx.Int32(lanes_per_tok)
        grid_stride = n_blocks * fx.Int32(lanes)
        g = bid * fx.Int32(lanes) + tid
        while g < total_lanes:
            tok = g // fx.Int32(lanes_per_tok)
            e0 = (g % fx.Int32(lanes_per_tok)) * fx.Int32(EPL)
            in_off = fx.Int64(tok) * fx.Int64(topk * stride_e) + fx.Int64(e0)
            row_off = fx.Int64(tok) * fx.Int64(hidden_dim) + fx.Int64(e0)
            raws = [
                fx.Vector(
                    fx.generic_load(
                        fx.add_offset(inp_iter, in_off + k * stride_e),
                        count=8,
                        nontemporal=True,
                    )
                )
                for k in range_constexpr(topk)
            ]
            if const_expr(add_shared):
                sh = fx.Vector(
                    fx.generic_load(
                        fx.add_offset(sh_iter, row_off),
                        count=8,
                        nontemporal=True,
                    )
                )
            if const_expr(ep_mode == 0):
                acc = fx.full(8, 0.0, fx.Float32)
                for k in range_constexpr(topk):
                    acc = acc + raws[k].bitcast(fx.BFloat16).to(fx.Float32)
                res = acc.to(fx.BFloat16)
                if const_expr(add_shared):
                    res = (
                        res.to(fx.Float32) + sh.bitcast(fx.BFloat16).to(fx.Float32)
                    ).to(fx.BFloat16)
                fx.ptr_store(
                    res.bitcast(fx.Int16).ir_value(), fx.add_offset(out_iter, row_off)
                )
            else:
                res_raws = [
                    fx.Vector(
                        fx.generic_load(
                            fx.add_offset(
                                res_iter,
                                (fx.Int64(tok) * fx.Int64(hc_mult) + fx.Int64(h))
                                * fx.Int64(hidden_dim)
                                + fx.Int64(e0),
                            ),
                            count=8,
                            nontemporal=True,
                        )
                    )
                    for h in range_constexpr(hc_mult)
                ]
                pm_vec = fx.Vector(
                    fx.generic_load(
                        fx.add_offset(pm_iter, fx.Int64(tok) * fx.Int64(hc_mult)),
                        count=4,
                    )
                )
                cm_vecs = [
                    fx.Vector(
                        fx.generic_load(
                            fx.add_offset(
                                cm_iter,
                                fx.Int64(tok) * fx.Int64(hc_mult * hc_mult)
                                + fx.Int64(h * hc_mult),
                            ),
                            count=4,
                        )
                    )
                    for h in range_constexpr(hc_mult)
                ]
                if const_expr(ep_mode == 2):
                    pre_vec = fx.Vector(
                        fx.generic_load(
                            fx.add_offset(prm_iter, fx.Int64(tok) * fx.Int64(hc_mult)),
                            count=4,
                        )
                    )
                acc = fx.full(8, 0.0, fx.Float32)
                for k in range_constexpr(topk):
                    acc = acc + raws[k].bitcast(fx.BFloat16).to(fx.Float32)
                res = acc.to(fx.BFloat16)
                if const_expr(add_shared):
                    res = (
                        res.to(fx.Float32) + sh.bitcast(fx.BFloat16).to(fx.Float32)
                    ).to(fx.BFloat16)
                xf = res.to(fx.Float32)
                rf = [
                    res_raws[h].bitcast(fx.BFloat16).to(fx.Float32)
                    for h in range_constexpr(hc_mult)
                ]
                if const_expr(ep_mode == 2):
                    c_acc = fx.full(8, 0.0, fx.Float32)
                for w in range_constexpr(hc_mult):
                    pm_w = fx.full(8, pm_vec[w], fx.Float32)
                    cm_0w = fx.full(8, cm_vecs[0][w], fx.Float32)
                    v_w = fmath.fma(xf, pm_w, rf[0] * cm_0w)
                    for h in range_constexpr(1, hc_mult):
                        cm_hw = fx.full(8, cm_vecs[h][w], fx.Float32)
                        v_w = fmath.fma(rf[h], cm_hw, v_w)
                    s_bf16 = v_w.to(fx.BFloat16)
                    if const_expr(ep_mode == 1):
                        out_w_off = (
                            fx.Int64(tok) * fx.Int64(hc_mult) + fx.Int64(w)
                        ) * fx.Int64(hidden_dim) + fx.Int64(e0)
                        fx.ptr_store(
                            s_bf16.bitcast(fx.Int16).ir_value(),
                            fx.add_offset(out_iter, out_w_off),
                        )
                    else:
                        pre_w = fx.full(8, pre_vec[w], fx.Float32)
                        prod_w = pre_w * s_bf16.to(fx.Float32)
                        c_acc = c_acc + prod_w
                if const_expr(ep_mode == 2):
                    c_out = c_acc.to(fx.BFloat16)
                    fx.ptr_store(
                        c_out.bitcast(fx.Int16).ir_value(),
                        fx.add_offset(out_iter, row_off),
                    )
            g = g + grid_stride

    default_stream = fx.Stream(None)

    @flyc.jit
    def run(
        arena: Int64,
        addr_sync_state: Int64,
        my_lsa_rank: Int32,
        addr_comb_inp: Int64,
        addr_out: Int64,
        cur_rank_num_token: Int32,
        addr_shared: Int64,
        addr_residual: Int64,
        addr_post_mix: Int64,
        addr_comb_mix: Int64,
        addr_pre_mix: Int64,
        n_blocks: Int32,
        stream=default_stream,
    ):
        ep_combine_fused_v2(
            arena,
            addr_sync_state,
            my_lsa_rank,
            addr_comb_inp,
            addr_out,
            cur_rank_num_token,
            addr_shared,
            addr_residual,
            addr_post_mix,
            addr_comb_mix,
            addr_pre_mix,
            n_blocks,
        ).launch(
            grid=(n_blocks, 1, 1),
            block=[lanes, 1, 1],
            stream=stream,
        )

    return run
