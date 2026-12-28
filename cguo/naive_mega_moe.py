# SPDX-License-Identifier: MIT
"""Naive MegaMoE single kernel for gfx950 (MI355X): the MegaMoEV2 small_m kernel
(aiter/ops/flydsl/kernels/mega_moe/mega_moe_small_m.py) rewritten to be read,
not to be fast.

One launch runs a whole EP MoE layer -- quantize, dispatch, GEMM1, GEMM2,
combine -- in the phases of small_m::

    phase     small_m                                  this file
    dispatch  workgroups 1..224 send one token each:   same protocol and row layout
              MXFP8 row once per destination rank,      (timed to match small_m)
              fixed slots, last producer flags ranks
    plan      every workgroup waits for the ranks'     same
              done flags, builds the plan in LDS
    GEMM1     864 units (48 M tiles x 18 N tiles),     864 units, per-XCD queues
              per-XCD queues, prefetch + LDS DMA ring   of complete M tiles
    1 -> 2    one ready count per M tile               same, except in the isolated GEMM benchmark
    GEMM2     960 units (48 x 20), the epilogue        960 units, same per-XCD queues,
              writes rows back to their source ranks    same epilogue
    combine   ticket; the last workgroup flags every   same protocol (timed to match)
              rank; the last 256 sum the top-k rows

GEMM1 and GEMM2 share naive_gemm.gemm. Both select BM32 for up to 32 live
rows in a tile and BM64 otherwise. The plan and a2 keep a 64-row tile stride.

Input layouts at bind_weights:

* weights: w1 [epr, 2I, D/2] FP4, rows [0, I) gate and [I, 2I) up; w2
  [epr, D, I/2]; scales [.., .., K/32] E8M0 bytes (the reference layout of
  test_mega_moe_v2._quantize_weights). Both weights and their scales are shuffled at bind time.
* activations: MXFP8, [rows, K] bytes and [rows, K/32] E8M0 bytes

Cross-rank: every symmetric tensor comes from the mori heap at the same offset
on every rank, so the address of a tensor on rank p is the local address +
peer_delta[p].

The grid is 2 x CUs and every workgroup must be resident at once (spin waits).
"""

import functools
import os
import sys

import flydsl.compiler as flyc
import flydsl.expr as fx
import mori.shmem as ms
import torch
from flydsl.compiler.protocol import dsl_size_of
from flydsl.expr import const_expr, ktrace, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from mori.shmem import mori_shmem_create_tensor

from aiter.jit.utils.chip_info import get_cdna4_num_xcds
from aiter.ops.flydsl.kernels import communication_ops_utils as comm
from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import make_lds_copy_ops
from aiter.ops.flydsl.kernels.quant_utils import emit_mx_e8m0_scale
from aiter.ops.flydsl.kernels.tensor_shim import (
    _run_compiled,
    buf_base_i64,
    buf_copy_load,
    buf_copy_store,
    current_stream_arg,
    ptr_arg,
    ptr_buf_tensor,
)
from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4
from aiter.utility.mx_types import MxDtypeInt, MxScaleRoundModeInt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from naive_gemm import BLOCK, TILE_M, WAVE, WAVES, cat8, gemm, stage_bytes  # noqa: E402

TILE_K = 256  # two 128-K MFMA steps share a packed weight scale dword
G1_COLS = 128  # activated columns of one GEMM1 unit (its 128 gate and 128 up weight rows)
G2_COLS = 256  # hidden columns of one GEMM2 unit
BYPASS = 17  # sc0 | sc1: the buffer access skips L1 and L2 (small_m's _SC0_SC1_CACHE)
LOG2E = 1.4426950408889634

# Per-rank state header. EP appends one GEMM1 completion counter per M tile.
ST_EPOCH = 0  # the last finished launch; its last workgroup writes it
ST_PRODUCED = 1  # producer workgroups whose sends have landed
ST_G1_DONE = 2  # grid barrier for the isolated GEMM benchmark only
ST_TICKET = 3  # combine tickets
HEAD_STRIDE = 16  # 64 bytes between XCD queue heads
ST_XCD_HEAD = HEAD_STRIDE
STATE_WORDS = ST_XCD_HEAD + 8 * HEAD_STRIDE  # gfx950 has at most eight XCDs


def _uniform(v):
    """v of the wave's first lane, in an SGPR (v_readfirstlane)."""
    return fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v)))


def _lane(v, k):
    """v of lane k, in an SGPR (v_readlane)."""
    return fx.Int32(rocdl.readlane(T.i32, fx.Int32(v), k))


def _mx_quant(vals, pair_lanes=False):
    """One 32-value block -> MXFP8: (E8M0, len(vals) / 4 dwords of FP8), the
    RoundUp scale 2^ceil(log2(amax / 448)) of small_m and quant.per_1x32_mx_quant.

    pair_lanes: the block is 16 values on each of two neighbouring lanes.
    """
    amax = fx.Float32(1e-10)
    for v in vals:
        amax = amax.maximumf(abs(fx.Float32(v)))
    if pair_lanes:
        amax = amax.maximumf(amax.shuffle_xor(1, WAVE))
    e8m0 = fx.Int32(emit_mx_e8m0_scale(amax, mode=MxScaleRoundModeInt.RoundUp, dtype=MxDtypeInt.FP8_E4M3))
    inv_scale = ((fx.Int32(254) - e8m0) << 23).bitcast(fx.Float32)  # 2^(127 - e8m0)
    q = [fx.Float32(v) * inv_scale for v in vals]
    words = []
    for i in range_constexpr(len(vals) // 4):
        packed = rocdl.cvt_pk_fp8_f32(T.i32, q[4 * i], q[4 * i + 1], fx.Int32(0), 0)
        packed = rocdl.cvt_pk_fp8_f32(T.i32, q[4 * i + 2], q[4 * i + 3], packed, 1)
        words.append(fx.Int32(packed))
    return e8m0, words


def _silu(gate, up, limit):
    """V4.1's SwiGLU: gate clamped to <= limit, up to [-limit, limit], silu(gate) * up."""
    g, u = fx.Float32(gate), fx.Float32(up)
    if limit > 0:
        g = g.minimumf(fx.Float32(limit))
        u = u.maximumf(fx.Float32(-limit)).minimumf(fx.Float32(limit))
    return g / (fx.Float32(1.0) + (g * fx.Float32(-LOG2E)).exp2()) * u


def _store_global_128(address, value):
    """16 bytes to an i64 global address that may differ per lane (another rank, say)."""
    fx.ptr_store(value, fx.inttoptr(fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 16), address))


@functools.cache
def build_naive_mega_moe(*, npes, epr, topk, model_dim, inter_dim, mtpr, grid, producers, reducers, swiglu_limit,
                         local_gemms=False):
    """Return the ``@flyc.jit`` launcher for one configuration."""
    D, I = model_dim, inter_dim
    XCDS = 1 if local_gemms else get_cdna4_num_xcds(grid // 2)
    E = npes * epr  # global experts
    CAP = npes * mtpr  # slots of one local expert: source rank s owns [s * mtpr, (s + 1) * mtpr)
    N1 = I // G1_COLS  # GEMM1 N tiles (V4.1-Flash: 18)
    N2 = D // G2_COLS  # GEMM2 N tiles (20)
    C1_PITCH = G1_COLS + 4  # fp32 of one LDS row of the C tile; +4 spreads the banks
    C2_PITCH = G2_COLS + 4
    TILE_WORDS = max(stage_bytes(TILE_K, max(D, I)), TILE_M * C2_PITCH * 4) // 4  # C reuses the A ring and scales
    SEGS = D // 1024  # dispatch: a row in 1024-value segments, 16 values a lane
    SC_DWORDS = D // 128  # E8M0 dwords of one row
    ROW_UNITS = D // 8  # 16-byte units of one bf16 row
    assert epr <= WAVE and npes <= WAVE and topk <= WAVE, "a lane per expert / rank / route"
    assert D % 1024 == 0 and SC_DWORDS <= WAVE and ROW_UNITS % WAVE == 0
    assert D > 0 and I > 0 and D % TILE_K == 0 and I % TILE_K == 0, f"D={D}, I={I} must be multiples of {TILE_K}"
    assert I % G1_COLS == 0 and D % G2_COLS == 0
    assert 0 < producers < grid and 0 < reducers <= grid

    @fx.struct
    class SharedStorage:
        tile: fx.Array[fx.Int32, TILE_WORDS, 16]  # GEMM K-tile stage, then the C tile (fp32)
        a_rows: fx.Array[fx.Int32, TILE_M, 16]  # the GEMM's A row of tile row r
        route: fx.Array[fx.Int32, TILE_M, 16]  # (src rank * mtpr + token) | k << 24; -1: empty row
        route_wt: fx.Array[fx.Float32, TILE_M, 16]  # the route's top-k weight
        rows: fx.Array[fx.Int32, WAVE, 16]  # plan: rows of local expert e
        incl: fx.Array[fx.Int32, WAVE, 16]  # plan: M tiles of local experts 0..e
        before: fx.Array[fx.Int32, WAVE * npes, 16]  # plan: rows of expert e from source ranks < s
        peer_base: fx.Array[fx.Int64, npes, 16]  # GEMM2 scatter: comb_inp address on each source rank
        word: fx.Array[fx.Int32, 4, 16]  # M tile count, combine ticket, claimed XCD unit

    # Cross-workgroup waits require both workgroups on each gfx950 CU to be resident.
    lds_bytes = dsl_size_of(SharedStorage)
    assert 2 * lds_bytes <= 160 * 1024, f"Two workgroups need {2 * lds_bytes} bytes of LDS per CU"

    name = f"naive_mega_moe_e{epr}x{npes}_k{topk}_d{D}_i{I}_t{mtpr}_g{grid}_r{reducers}"
    if local_gemms:
        name += "_local_gemms"

    @flyc.kernel(name=name, known_block_size=[BLOCK, 1, 1])
    def kernel(
        x: fx.Pointer,  # [n, D] bf16 tokens
        ids: fx.Pointer,  # [n, topk] int32 global expert ids
        wts: fx.Pointer,  # [n, topk] fp32 route weights
        n_tok: fx.Int32,
        rank: fx.Int32,
        w1: fx.Pointer,  # [epr, 2I, D/2] FP4
        w1s: fx.Pointer,  # [epr, 2I, D/32] E8M0
        w2: fx.Pointer,  # [epr, D, I/2] FP4
        w2s: fx.Pointer,  # [epr, D, I/32] E8M0
        tok_rows: fx.Pointer,  # sym [npes * mtpr, D] FP8: received rows, row = src rank * mtpr + token
        tok_scales: fx.Pointer,  # sym [npes * mtpr, D/32] E8M0
        srcmap: fx.Pointer,  # sym [epr, CAP] int32: slot -> (src rank * mtpr + token) | k << 24
        route_w: fx.Pointer,  # sym [epr, CAP] fp32: slot -> route weight
        counts: fx.Pointer,  # sym [2, epr, npes] int32: rows of (epoch half, local expert, src rank)
        disp_flag: fx.Pointer,  # sym [npes] int32: epoch of src rank's landed dispatch
        comb_inp: fx.Pointer,  # sym [mtpr * topk, D] bf16: GEMM2 rows, row = token * topk + k
        comb_flag: fx.Pointer,  # sym [npes] int32: epoch of src rank's landed GEMM2 rows
        state: fx.Pointer,  # header plus max_tiles int32 counters (header only for local_gemms)
        send_cnt: fx.Pointer,  # [E] int32: this rank's routes to each global expert
        a2: fx.Pointer,  # [M tiles * 64, I] FP8: GEMM2's A
        a2s: fx.Pointer,  # [M tiles * 64, I/32] E8M0
        out: fx.Pointer,  # [mtpr, D] bf16
        peer_delta: fx.Pointer,  # [npes] int64: address on rank p - local address
    ):
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % WAVE
        row16 = lane % 16  # MFMA operand / output row of this lane
        g = lane // 16  # its 16-byte K group / 4-column output group
        wave = _uniform(tid // WAVE)
        bid = fx.Int32(fx.block_idx.x)
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        stage = fx.Int32(fx.ptrtoint(lds.tile.ptr))  # byte address, for the 16-byte LDS copies
        a_rows, route, route_wt = lds.a_rows.ptr, lds.route.ptr, lds.route_wt.ptr
        peer_base = lds.peer_base.ptr
        rows, incl, before, word = lds.rows.ptr, lds.incl.ptr, lds.before.ptr, lds.word.ptr
        ld128, st128 = make_lds_copy_ops(128)
        addr = buf_base_i64  # i64 address of a pointer argument
        ids_t, wts_t = ptr_buf_tensor(ids), ptr_buf_tensor(wts, fx.Float32)
        delta_t = ptr_buf_tensor(peer_delta, fx.Int64)
        state_t, counts_t, send_cnt_t = ptr_buf_tensor(state), ptr_buf_tensor(counts), ptr_buf_tensor(send_cnt)
        srcmap_t, route_w_t = ptr_buf_tensor(srcmap), ptr_buf_tensor(route_w, fx.Float32)

        ktrace.mark("p0_entry")
        # This launch's epoch: the last launch's, which its last workgroup wrote, + 1 (same on every rank).
        epoch = _uniform(buf_copy_load(state_t, ST_EPOCH, cache_modifier=BYPASS)) + 1
        half = epoch & 1  # the expert counters come in two halves, used on alternate epochs
        if const_expr(local_gemms):
            half = fx.Int32(0)  # one prefilled set of route counts, reused by every replay

        def g1_count_addr(m_tile):
            return addr(state) + fx.Int64(STATE_WORDS + m_tile) * 4

        def tile_rows(m_tile, a_is_a2, a_rows, route, route_wt):
            """Fill the row tables and return the expert, BM32 predicate and optional A2 wait."""
            # Its expert = the number of experts whose tiles end at or before it (a lane per expert).
            hits = (incl[lane] <= m_tile).select(1, 0)
            for s in range_constexpr(6):
                hits = hits + hits.shuffle_xor(1 << s, WAVE)
            e = _uniform(hits)
            e_rows = _uniform(rows[e])
            # Match small_m's round-robin distribution across this expert's tiles.
            tiles = (e_rows + TILE_M - 1) // TILE_M
            tile = m_tile - (_uniform(incl[e]) - tiles)
            # BM32 fits when the tile's 33rd row is past the end of the expert.
            half_height = tile + (TILE_M // 2) * tiles >= e_rows
            if tid < TILE_M:
                i = tile + tid * tiles
                src = fx.Int32(0)
                start = fx.Int32(0)
                for s in range_constexpr(1, npes):
                    b = before[e * npes + s]
                    past = i >= b
                    src = past.select(s, src)
                    start = past.select(b, start)
                ok = i < e_rows
                slot = ok.select(e * CAP + src * mtpr + i - start, 0)
                info = ok.select(srcmap_t[slot], -1)
                route[tid] = info
                route_wt[tid] = ok.select(route_w_t[slot], fx.Float32(0.0))
                if const_expr(a_is_a2):  # GEMM2: GEMM1 wrote the tile's rows at m_tile * 64
                    a_rows[tid] = m_tile * TILE_M + tid
                else:  # GEMM1: the received token row (row 0 for an empty row)
                    a_rows[tid] = ok.select(info & 0xFFFFFF, 0)
            if const_expr(a_is_a2 and not local_gemms):
                # GEMM2 defers the row-table barrier until after priming both W2 steps.
                return e, half_height, (g1_count_addr(m_tile), N1)
            fx.barrier()
            return e, half_height, None

        def dispatch():
            # Wave 0 of workgroups 1..producers takes tokens bid - 1, bid - 1 + producers, ... For each:
            #   (a) lane k < topk is route k. It takes a place among this rank's routes to its expert from
            #       the local counter send_cnt, so its slot on the destination is
            #       local expert * CAP + rank * mtpr + place; it adds 1 to the destination's
            #       counts[half][local expert][rank] and stores its srcmap / route_w slot there.
            #   (b) the row is quantized to MXFP8 once and stored once per destination rank (routes to one
            #       rank share it), into tok_rows[rank * mtpr + token] there.
            # Then the workgroup waits for its stores; the last producer to finish flags every rank.
            if (bid >= 1) & (bid <= producers):
                if wave == 0:
                    for t in range(bid - 1, n_tok, fx.Int32(producers)):
                        # (a) routes
                        k_ok = lane < topk
                        r_idx = t * topk + k_ok.select(lane, 0)
                        expert = ids_t[r_idx]
                        valid = k_ok & (expert >= 0) & (expert < E)
                        expert = valid.select(expert, 0)
                        dest = expert // epr
                        local_e = expert - dest * epr
                        delta = delta_t[dest]
                        if valid:
                            place = fx.Int32(comm.atomic_add_agent(addr(send_cnt) + fx.Int64(expert) * 4, fx.Int32(1)))
                            count_at = ((half * epr + local_e) * npes + rank) * 4
                            comm.atomic_add_system(addr(counts) + delta + fx.Int64(count_at), fx.Int32(1))
                            slot = fx.Int64(local_e * CAP + rank * mtpr + place) * 4
                            comm.store_i32_global(addr(srcmap) + delta + slot, (rank * mtpr + t) | (lane << 24))
                            comm.store_i32_global(addr(route_w) + delta + slot, wts_t[r_idx].bitcast(fx.Int32))

                        # (b) the row, small_m's layout: segment c, lane l holds values [1024c + 16l, +16), so
                        #     one store instruction writes 1 KB in a row; neighbouring lanes share a scale.
                        x_t = ptr_buf_tensor(addr(x) + fx.Int64(t) * (2 * D), fx.Int32, unit_elems=4)
                        segs, scales = [], []
                        for c in range_constexpr(SEGS):
                            vals = []
                            for h in range_constexpr(2):
                                bf = buf_copy_load(x_t, c * 128 + lane * 2 + h, unit_elems=4).bitcast(fx.BFloat16)
                                vals += [bf[i] for i in range_constexpr(8)]
                            e8m0, words = _mx_quant(vals, pair_lanes=True)
                            segs.append(Vec.from_elements(words, fx.Int32))
                            scales.append(e8m0)
                        # Scale dword w (lane w < SC_DWORDS) = the E8M0 of blocks 4w .. 4w + 3, i.e. of
                        # segment w // 8, lanes 8 (w % 8) + 0, 2, 4, 6.
                        scale_dw = fx.Int32(0)
                        for c in range_constexpr(SEGS):
                            dw = fx.Int32(0)
                            for i in range_constexpr(4):
                                byte = fx.Int32(fx.gpu.shuffle_idx(scales[c], (lane % 8) * 8 + 2 * i, WAVE))
                                dw = dw | (byte << (8 * i))
                            scale_dw = (lane // 8 == c).select(dw, scale_dw)

                        dest_or_none = valid.select(dest, -1)
                        row = fx.Int64(rank * mtpr + t)
                        for k in range_constexpr(topk):
                            d_k = _lane(dest_or_none, k)
                            first = d_k >= 0  # route k is the token's first route to rank d_k
                            for j in range_constexpr(k):
                                first = first & (_lane(dest_or_none, j) != d_k)
                            if first:
                                peer = fx.Int64(comm.wave_uniform_i64(delta_t[d_k]))
                                row_t = ptr_buf_tensor(addr(tok_rows) + peer + row * D, fx.Int32, unit_elems=4)
                                sc_t = ptr_buf_tensor(addr(tok_scales) + peer + row * (D // 32))
                                for c in range_constexpr(SEGS):
                                    buf_copy_store(row_t, c * WAVE + lane, segs[c], unit_elems=4)
                                if lane < SC_DWORDS:
                                    sc_t[lane] = scale_dw
                rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)  # this workgroup's remote stores landed
                fx.barrier()
                ktrace.mark("d1_sends_drained")
                if wave == 0:
                    last = fx.Int32(0)
                    if lane == 0:
                        comm.fence_system_release()
                        old = fx.Int32(comm.atomic_add_agent(addr(state) + ST_PRODUCED * 4, fx.Int32(1)))
                        last = (old + 1 == epoch * producers).select(1, 0)
                    if _lane(last, 0) != 0:
                        # The last producer: every producer's stores have landed. Lane p flags rank p.
                        comm.fence_system_acquire()
                        if lane < npes:
                            comm.store_i32_system(addr(disp_flag) + delta_t[lane], rank, epoch)
            ktrace.mark("p1_sent")

        xcd = fx.Int32(0) if const_expr(local_gemms) else comm.hw_xcc_id() % XCDS
        work_head = addr(state) + fx.Int64(ST_XCD_HEAD + xcd * HEAD_STRIDE) * 4

        def claim(word):
            # The next plan or tile barrier broadcasts the claim to all four waves.
            if tid == 0:
                word[2] = fx.Int32(comm.atomic_add_agent(work_head, fx.Int32(1)))

        def plan(rows, incl, before, word, peer_base):
            if const_expr(not local_gemms):
                claim(word)
            # Wave 0 waits for every source rank's flag, reads counts[half][e][s] (lane e: local expert e)
            # and builds in LDS: rows[e], before[e][s] (rows of e from ranks < s) and incl[e], the M tiles
            # of experts 0..e. M tiles go by expert: expert e owns [incl[e] - tiles(e), incl[e]).
            if wave == 0:
                if const_expr(not local_gemms):
                    if lane < npes:
                        comm.spin_until_eq_i32(addr(disp_flag) + fx.Int64(lane) * 4, epoch)
                    comm.invalidate_l1()
                ktrace.mark("p2a_flags")
                e_ok = lane < epr
                e = e_ok.select(lane, 0)
                base = (half * epr + e) * npes
                # Fetch four adjacent source counts at a time before the prefix scan.
                if const_expr(npes % 4 == 0):
                    counts4 = ptr_buf_tensor(counts, fx.Int32, unit_elems=4)
                    quads = [
                        buf_copy_load(counts4, base // 4 + q, unit_elems=4, cache_modifier=BYPASS)
                        for q in range_constexpr(npes // 4)
                    ]
                total = fx.Int32(0)
                for s in range_constexpr(npes):
                    if e_ok:
                        before[e * npes + s] = total
                    if const_expr(npes % 4 == 0):
                        total = total + quads[s // 4][s % 4]
                    else:
                        total = total + buf_copy_load(counts_t, base + s, cache_modifier=BYPASS)
                total = e_ok.select(total, 0)
                tiles_incl = (total + TILE_M - 1) // TILE_M
                for off in range_constexpr(6):  # inclusive scan over the lanes
                    prev = fx.Int32(fx.shuffle_up(tiles_incl, 1 << off, WAVE))
                    tiles_incl = tiles_incl + (lane >= (1 << off)).select(prev, 0)
                rows[lane] = total
                incl[lane] = e_ok.select(tiles_incl, 1 << 30)
                if lane == 0:
                    word[0] = _lane(tiles_incl, epr - 1)
            # Wave 1 caches the scatter destinations while wave 0 builds the plan.
            if (wave == 1) & (lane < npes):
                peer_base[lane] = addr(comb_inp) + delta_t[lane]
            fx.barrier()
            num_tiles = _uniform(word[0])
            ktrace.mark("p2_plan")
            return num_tiles

        def store_a2_mxfp8(acc, bm, m_tile, n_tile, a2_t, a2s_t):
            # acc[0..1]: gate rows, acc[2..3]: the same up rows; lane value i = (row 16m + row16,
            # column 16j + 4g + i of the wave's 32)
            for s in range_constexpr(2):
                for m in range_constexpr(bm // 16):
                    gate, up = Vec(acc[s][m].load()), Vec(acc[2 + s][m].load())
                    act = Vec.from_elements([_silu(gate[i], up[i], swiglu_limit) for i in range_constexpr(4)], fx.Float32)
                    r = m * 16 + row16
                    st128(stage, (r * C1_PITCH + wave * 32 + s * 16 + g * 4) * 4, act.bitcast(fx.Int32))
            fx.barrier()
            # Four threads quantize each computed row, one 32-column block each.
            if tid < bm * 4:
                r = tid // 4
                blk = tid % 4
                vals = []
                for q in range_constexpr(8):
                    v = Vec(ld128(stage, (r * C1_PITCH + blk * 32 + q * 4) * 4)).bitcast(fx.Float32)
                    vals += [v[i] for i in range_constexpr(4)]
                e8m0, words = _mx_quant(vals)
                a2_row = m_tile * TILE_M + r
                col = n_tile * G1_COLS + blk * 32
                for h in range_constexpr(2):
                    buf_copy_store(a2_t, (a2_row * I + col) // 16 + h, Vec.from_elements(words[4 * h:4 * h + 4], fx.Int32),
                                   unit_elems=4)  # fmt: skip
                a2s_t[a2_row * (I // 32) + col // 32] = e8m0.to(fx.Int8)

        def scatter_bf16(acc, bm, n_tile, route, route_wt):
            for j in range_constexpr(4):
                for m in range_constexpr(bm // 16):
                    r = m * 16 + row16
                    val = Vec(acc[j][m].load()) * route_wt[r]
                    st128(stage, (r * C2_PITCH + wave * 64 + j * 16 + g * 4) * 4, val.bitcast(fx.Int32))
            fx.barrier()
            # Thread t sends pieces t, t + BLOCK, ... of 8 BF16 values each.
            # Prepare all peer addresses and values before issuing the masked stores.
            stores = []
            for p in range_constexpr(bm * G2_COLS // 8 // BLOCK):
                piece = p * BLOCK + tid
                r = piece // (G2_COLS // 8)
                q = piece % (G2_COLS // 8)
                at = (r * C2_PITCH + q * 8) * 4
                bf8 = cat8(ld128(stage, at), ld128(stage, at + 16)).bitcast(fx.Float32).to(fx.BFloat16)
                info = route[r]
                valid = info >= 0
                info = valid.select(info, 0)  # Keep the peer_base lookup in bounds for padding.
                src_row = info & 0xFFFFFF
                src = src_row // mtpr
                dst_row = (src_row % mtpr) * topk + (info >> 24)
                col = n_tile * G2_COLS + q * 8
                dst = peer_base[src] + (fx.Int64(dst_row) * D + fx.Int64(col)) * 2
                stores.append((valid, dst, bf8.bitcast(fx.Int32)))
            for valid, dst, value in stores:
                if valid:
                    _store_global_128(dst, value)

        def run_gemm(num_tiles, use_a2, a_rows, route, route_wt, a2, a2s):
            if const_expr(use_a2):
                n_tiles = N2
                k = I
                a, a_scale = addr(a2), addr(a2s)
                weights, scales = addr(w2), addr(w2s)
                weight_rows = D
            else:
                n_tiles = N1
                k = D
                a, a_scale = addr(tok_rows), addr(tok_scales)
                weights, scales = addr(w1), addr(w1s)
                weight_rows = 2 * I
                a2_t = ptr_buf_tensor(a2, fx.Int32, unit_elems=4)
                a2s_t = ptr_buf_tensor(a2s, fx.Int8)

            # Both stages own the same whole M tiles. The claim that ends a WG's
            # GEMM1 loop already holds its first GEMM2 unit, if there is one.
            lo = xcd * num_tiles // XCDS
            size = (xcd + 1) * num_tiles // XCDS - lo
            start = size * N1 if const_expr(use_a2) else fx.Int32(0)
            unit = bid if const_expr(local_gemms) else _uniform(word[2]) - start
            while unit < size * n_tiles:
                if const_expr(use_a2):
                    ktrace.range_push("g2_unit")
                    if const_expr(local_gemms):
                        ktrace.mark("g2_go")
                else:
                    ktrace.range_push("g1_unit")

                m_tile = _uniform(unit // n_tiles + lo)
                n_tile = _uniform(unit % n_tiles)
                expert, half_height, a2_wait = tile_rows(m_tile, use_a2, a_rows, route, route_wt)
                e = fx.Int64(expert)
                if const_expr(use_a2):
                    col0 = n_tile * G2_COLS + wave * 64
                    w_rows = [col0 + 16 * j for j in range_constexpr(4)]
                else:
                    col0 = n_tile * G1_COLS + wave * 32
                    w_rows = [col0, col0 + 16]  # each block supplies both gate and up

                def run_tile(bm):
                    if const_expr(local_gemms):
                        ktrace.mark("compute_m", bm)
                    acc = gemm(
                        stage, a, a_scale, a_rows,
                        weights + e * (weight_rows * k // 2),
                        scales + e * (weight_rows * (k // 32)),
                        w_rows, k=k, tile_k=TILE_K, bm=bm, a2_wait=a2_wait,
                    )  # fmt: skip
                    if const_expr(use_a2):
                        scatter_bf16(acc, bm, n_tile, route, route_wt)
                    else:
                        store_a2_mxfp8(acc, bm, m_tile, n_tile, a2_t, a2s_t)

                if half_height:
                    run_tile(TILE_M // 2)
                else:
                    run_tile(TILE_M)
                if const_expr(not local_gemms):
                    claim(word)
                if const_expr(not use_a2 and not local_gemms):
                    rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                fx.barrier()
                if const_expr(not use_a2 and not local_gemms):
                    # All waves have finished their stores to the shared XCD L2.
                    if tid == 0:
                        comm.atomic_add_agent(g1_count_addr(m_tile), fx.Int32(1))
                ktrace.range_pop()
                unit = unit + grid if const_expr(local_gemms) else _uniform(word[2]) - start

            if const_expr(use_a2):
                ktrace.mark("p5_g2_done")
            else:
                ktrace.mark("p3_g1_done")

        def local_gemm_barrier():
            # Keep the isolated benchmark's GEMM timing intervals disjoint.
            rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            fx.barrier()
            if tid == 0:
                comm.fence_agent_release()
                comm.atomic_add_agent(addr(state) + ST_G1_DONE * 4, fx.Int32(1))
                comm.spin_until_eq_i32(addr(state) + ST_G1_DONE * 4, epoch * grid)
                comm.fence_agent_acquire()
            fx.barrier()

        def combine(comb_inp, word, num_tiles):
            # Each workgroup takes a ticket once its own remote stores have landed. The last ticket (every
            # workgroup of this rank is done) flags every rank, then resets this launch's counters and
            # writes the epoch back. The last `reducers` tickets wait for every rank's flag and sum each
            # token's top-k rows into out.
            rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
            fx.barrier()
            ktrace.mark("c0_stores_drained")
            if tid == 0:
                old = fx.Int32(comm.atomic_add_agent(addr(state) + ST_TICKET * 4, fx.Int32(1)))
                word[1] = old - (epoch - 1) * grid
            fx.barrier()
            ticket = _uniform(word[1])
            ktrace.mark("c1_ticket", ticket)
            if ticket == grid - 1:
                if tid < npes:
                    comm.fence_system_acquire()
                    comm.fence_system_release()
                    comm.store_i32_system(addr(comb_flag) + delta_t[tid], rank, epoch)
                # Every workgroup of this rank has read the plan and the epoch.
                for i in range_constexpr((epr * npes + BLOCK - 1) // BLOCK):
                    idx = tid + i * BLOCK
                    if idx < epr * npes:
                        buf_copy_store(counts_t, half * (epr * npes) + idx, fx.Int32(0), cache_modifier=BYPASS)
                for i in range_constexpr((E + BLOCK - 1) // BLOCK):
                    idx = tid + i * BLOCK
                    if idx < E:
                        buf_copy_store(send_cnt_t, idx, fx.Int32(0), cache_modifier=BYPASS)
                # All readers have retired. Reset each XCD queue and the tile counts for replay.
                if tid < XCDS:
                    buf_copy_store(state_t, ST_XCD_HEAD + tid * HEAD_STRIDE, fx.Int32(0), cache_modifier=BYPASS)
                for m in range(tid, num_tiles, fx.Int32(BLOCK)):
                    buf_copy_store(state_t, STATE_WORDS + m, fx.Int32(0), cache_modifier=BYPASS)
                if tid == 0:
                    buf_copy_store(state_t, ST_EPOCH, epoch, cache_modifier=BYPASS)
            first_reducer = grid - reducers
            if ticket >= first_reducer:
                if tid < npes:
                    comm.spin_until_eq_i32(addr(comb_flag) + fx.Int64(tid) * 4, epoch)
                    comm.invalidate_l1()
                fx.barrier()
                ktrace.mark("c2_flags")
                # Item = (token, 64-unit piece of its row); a wave sums one item at a time.
                comb_t = ptr_buf_tensor(comb_inp, fx.Int32, unit_elems=4)
                out_t = ptr_buf_tensor(out, fx.Int32, unit_elems=4)
                pieces = ROW_UNITS // WAVE
                worker = (ticket - first_reducer) * WAVES + wave
                for item in range(worker, n_tok * pieces, fx.Int32(reducers * WAVES)):
                    tok = item // pieces
                    unit = (item % pieces) * WAVE + lane
                    total = Vec.filled(8, 0.0, fx.Float32)
                    for k in range_constexpr(topk):
                        eid = ids_t[tok * topk + k]
                        ok = (eid >= 0) & (eid < E)  # a dropped route wrote no row
                        row_k = buf_copy_load(comb_t, (tok * topk + k) * ROW_UNITS + unit, unit_elems=4, cache_modifier=2)
                        row_k = Vec.from_elements([ok.select(row_k[i], 0) for i in range_constexpr(4)], fx.Int32)
                        total = total + row_k.bitcast(fx.BFloat16).to(fx.Float32)
                    buf_copy_store(out_t, tok * ROW_UNITS + unit, total.to(fx.BFloat16).bitcast(fx.Int32), unit_elems=4)
                if const_expr(ktrace.tracing_enabled()):
                    rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
                    ktrace.mark("c3_reduced")
            if const_expr(ktrace.tracing_enabled()):
                ktrace.mark("p9_end")

        # FlyDSL emits these stages into one kernel.
        if const_expr(not local_gemms):
            dispatch()
        num_tiles = plan(rows, incl, before, word, peer_base)
        run_gemm(num_tiles, False, a_rows, route, route_wt, a2, a2s)
        if const_expr(local_gemms):
            local_gemm_barrier()
        ktrace.mark("p4_plan_nv")
        run_gemm(num_tiles, True, a_rows, route, route_wt, a2, a2s)
        if const_expr(local_gemms):
            # The grid barrier above ensures every workgroup has read the old epoch.
            if (bid == 0) & (tid == 0):
                buf_copy_store(state_t, ST_EPOCH, epoch, cache_modifier=BYPASS)
        else:
            combine(comb_inp, word, num_tiles)

    value_attrs = {"rocdl.waves_per_eu": 2, "rocdl.flat_work_group_size": f"{BLOCK},{BLOCK}"}

    @flyc.jit
    def launch(
        x: fx.Pointer, ids: fx.Pointer, wts: fx.Pointer, n_tok: fx.Int32, rank: fx.Int32,
        w1: fx.Pointer, w1s: fx.Pointer, w2: fx.Pointer, w2s: fx.Pointer,
        tok_rows: fx.Pointer, tok_scales: fx.Pointer, srcmap: fx.Pointer, route_w: fx.Pointer,
        counts: fx.Pointer, disp_flag: fx.Pointer, comb_inp: fx.Pointer, comb_flag: fx.Pointer,
        state: fx.Pointer, send_cnt: fx.Pointer, a2: fx.Pointer, a2s: fx.Pointer, out: fx.Pointer,
        peer_delta: fx.Pointer,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):  # fmt: skip
        kernel(
            x, ids, wts, n_tok, rank, w1, w1s, w2, w2s, tok_rows, tok_scales, srcmap, route_w, counts,
            disp_flag, comb_inp, comb_flag, state, send_cnt, a2, a2s, out, peer_delta,
            value_attrs=value_attrs,
        ).launch(grid=(grid, 1, 1), block=(BLOCK, 1, 1), stream=stream)  # fmt: skip

    return launch


class NaiveMegaMoE:
    """The naive MegaMoE of one rank. Construction is collective: every rank allocates the
    symmetric tensors in the same order."""

    def __init__(self, *, rank, world_size, model_dim, inter_dim, experts, topk, mtpr=256, swiglu_limit=10.0,
                 producers=224, reducers=256, device=None):  # fmt: skip
        self.device = device or torch.device("cuda", torch.cuda.current_device())
        num_cu = torch.cuda.get_device_properties(self.device).multi_processor_count
        self.rank, self.npes = rank, world_size
        self.model_dim, self.inter_dim, self.topk, self.mtpr = model_dim, inter_dim, topk, mtpr
        self.experts, self.epr = experts, experts // world_size
        self.grid = 2 * num_cu  # two workgroups a CU, all resident
        self.producers, self.reducers = producers, min(reducers, self.grid)
        D, I, npes, epr = model_dim, inter_dim, world_size, self.epr
        rows = npes * mtpr
        max_tiles = (rows * min(topk, epr) + TILE_M - 1) // TILE_M + epr

        def sym(shape, dtype):
            t = mori_shmem_create_tensor(shape, dtype)
            t.zero_()
            return t

        # Symmetric heap (same order, same offsets on every rank): other ranks write these.
        self.tok_rows = sym((rows, D), torch.uint8)
        self.tok_scales = sym((rows, D // 32), torch.uint8)
        self.srcmap = sym((epr, rows), torch.int32)
        self.route_w = sym((epr, rows), torch.float32)
        self.counts = sym((2, epr, npes), torch.int32)
        self.disp_flag = sym((npes,), torch.int32)
        self.comb_inp = sym((mtpr * topk, D), torch.bfloat16)
        self.comb_flag = sym((npes,), torch.int32)
        ms.shmem_barrier_all()
        base = self.tok_rows.data_ptr()
        delta = [ms.shmem_ptr_p2p(base, rank, p) - base for p in range(npes)]
        for t in (self.tok_scales, self.srcmap, self.route_w, self.counts, self.disp_flag, self.comb_inp,
                  self.comb_flag):  # fmt: skip
            for p in range(npes):
                assert ms.shmem_ptr_p2p(t.data_ptr(), rank, p) - t.data_ptr() == delta[p], "heap offsets differ"
        self.peer_delta = torch.tensor(delta, dtype=torch.int64, device=self.device)
        # Local
        self.state = torch.zeros(STATE_WORDS + max_tiles, dtype=torch.int32, device=self.device)
        self.send_cnt = torch.zeros(npes * epr, dtype=torch.int32, device=self.device)
        self.a2 = torch.zeros((max_tiles * TILE_M, I), dtype=torch.uint8, device=self.device)
        self.a2s = torch.zeros((max_tiles * TILE_M, I // 32), dtype=torch.uint8, device=self.device)
        self.out = torch.zeros((mtpr, D), dtype=torch.bfloat16, device=self.device)
        self.launch = build_naive_mega_moe(
            npes=npes, epr=epr, topk=topk, model_dim=D, inter_dim=I, mtpr=mtpr, grid=self.grid,
            producers=producers, reducers=self.reducers, swiglu_limit=float(swiglu_limit),
        )  # fmt: skip
        self.weights = None

    def bind_weights(self, w1, w1_scale, w2, w2_scale):
        """Unshuffled MXFP4 weights: w1 [epr, 2I, D/2], w2 [epr, D, I/2], E8M0 scales [.., .., K/32]."""
        w1 = shuffle_weight_a16w4(w1.contiguous(), 16, True)
        w1_scale = shuffle_scale_a16w4(w1_scale.reshape(-1, self.model_dim // 32), self.epr, True)
        w2 = shuffle_weight_a16w4(w2.contiguous(), 16, False)
        w2_scale = shuffle_scale_a16w4(w2_scale.reshape(-1, self.inter_dim // 32), self.epr, False)
        self.weights = tuple(t.contiguous() for t in (w1, w1_scale, w2, w2_scale))

    def forward(self, x, wts, ids):
        """Run one fused MegaMoE layer and return the local tokens' outputs."""
        n = x.shape[0]
        assert 0 < n <= self.mtpr and x.dtype == torch.bfloat16 and ids.dtype == torch.int32
        assert wts.dtype == torch.float32 and self.weights is not None
        x, wts, ids = x.contiguous(), wts.contiguous(), ids.contiguous()
        w1, w1s, w2, w2s = self.weights
        _run_compiled(
            self.launch, ptr_arg(x), ptr_arg(ids), ptr_arg(wts), n, self.rank,
            ptr_arg(w1), ptr_arg(w1s), ptr_arg(w2), ptr_arg(w2s),
            ptr_arg(self.tok_rows), ptr_arg(self.tok_scales), ptr_arg(self.srcmap), ptr_arg(self.route_w),
            ptr_arg(self.counts), ptr_arg(self.disp_flag), ptr_arg(self.comb_inp), ptr_arg(self.comb_flag),
            ptr_arg(self.state), ptr_arg(self.send_cnt), ptr_arg(self.a2), ptr_arg(self.a2s), ptr_arg(self.out),
            ptr_arg(self.peer_delta), current_stream_arg(),
        )  # fmt: skip
        return self.out[:n]

    __call__ = forward
