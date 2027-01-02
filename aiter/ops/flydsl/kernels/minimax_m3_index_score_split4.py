# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#
# Portions derived from inferact/amd-kernels (indexer/indexer_nvfp4_d128_p128_top16:
# split4/decode_score.py, split4/kernel.py, score_decode/kernel.py,
# score_prefill/kernel.py), licensed under the Apache License, Version 2.0:
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
# You may obtain a copy of the Apache License at
# http://www.apache.org/licenses/LICENSE-2.0
# Changes: every block scored (no forced-block sentinels), replicated cache
# only, aiter's legacy buffer_ops, no amd-kernels package dependencies; the fused
# top-16 tail selects with aiter's ``sparse_pa_nvfp4_select`` on scaled scores.

"""MiniMax-M3 decode index scorer split over four GPUs by context (FlyDSL, gfx950, TP4).

At TP4 each rank owns one index head and the NVFP4 index-K cache is the same on
every rank (one index-K head shared by all index heads). The one-GPU scorer
then runs M = 1 x query_len rows against every block. Here rank ``me`` scores
the blocks ``b % 4 == me`` of all four heads instead (QL = 1 + draft length rows
per request, up to 8: column 16 g + c of MFMA group g is head c % 4, row
4 g + c // 4) and stores head h's raw ``max(q . k)`` straight into rank h's
receive buffer [rows, S] fp32 over xGMI, in the rank-owned order: per 64-block
chunk c, rank r's blocks 64 c + 4 j + r at 64 c + 16 r + j (16 B stores; the
host's restore puts a row back in natural order times the score scale). Each
rank first copies its own e4m3 index-q rows to slot ``me`` of every rank's
index-q receive buffer and raises a per-request flag; a wave issues its first
page's loads before it waits for its requests' flags, and scores a page only
once all four sources' rows of its request have arrived.

Per tile the math is ``minimax_m3_index_score``'s NVFP4 ``k_round="e4m3"`` arm:
K = e4m3_rn_satfinite(e2m1 * scale) through a 256-entry LDS table, one
``v_mfma_f32_16x16x128_f8f6f4`` per 16-token tile, the max over the row's
visible tokens (-inf past them), so the restored scores equal that scorer's bit
for bit.

Work: the rank's runs (its 16 blocks of a chunk) of every request, prefix-summed
in LDS; workgroup g takes runs g, g + grid, ..., wave w quarter w (4 blocks) of
each. A call of at most UNIT_MAX / 4 runs splits each run into four 4-block
units instead, wave w its block w, and one of at most HALF_MAX / 2 runs into two
8-block halves, wave w its blocks 2 w and 2 w + 1 (32 B peer stores). The last
workgroup collects every done word of its rank, signals every rank and waits for
the four, so this rank's receive buffer is complete when the kernel ends.

No tickets and no atomics on a shared word: a workgroup stores its call count
into its own flag word on every receiver once its stores are drained, and the
waiters spin on the words they need. Call counts live on the device, so the
handshake replays in CUDA graphs. Every rank must issue the same calls in the
same order: a rank that skips one leaves the others waiting, until the
bounded wait (MAX_POLLS) traps. A peer's scores of call
n + 1 land in this rank's receive buffer only after this rank's index-q rows of
call n + 1, i.e. after everything this rank queued before that call on its
stream (the restore of call n included).

Fused top-16 (``topk``, <= TK_MAX_ROWS rows): the scaled scores go into a receive
buffer that is all MARKER between calls; the last workgroups (dispatched last,
so they never keep a scoring workgroup off a CU) each spin (bounded) until their
row holds no MARKER, select it as ``sparse_pa_nvfp4_decode(index_score=...)``
does, and write MARKER back. A peer pushes call n + 1 only after this rank's
index-q rows of call n + 1, so the reset lands first.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir as _mlir_ir
from flydsl._mlir.dialects import arith as _arith
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.compiler.ast_rewriter import ASTRewriter
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr import rocdl as _rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.sparse_pa_nvfp4_select import (
    CAND_DWORDS,
    SEL_DWORDS,
    TMP_DWORDS,
    first_window,
    row_top16_prologue,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)

# ---------------------------------------------------------------------------
# Geometry of the NVFP4 index page and of the four-GPU split
# ---------------------------------------------------------------------------
BLK = 128  # tokens per block (one page)
D = 128  # index head dim
PAGE_CODES = BLK * D // 2  # [128 x 64 B] e2m1 codes, then [128 x 8 B] e4m3 group scales
PAGE_BYTES = PAGE_CODES + BLK * 8
MT = BLK // 16  # token tiles per page
NT = 2  # buffer cache policy of the page loads
PERM_EVEN, PERM_ODD = 0x06040200, 0x07050301
CP_CH = 16  # blocks per run of one rank
WORLD = 4
SYS = 0x11  # sc0 | sc1: system-coherent

# flag words per rank (uncached int32):
# [SC_FLAGS + p]: source p's scorer done; [SC_DONE + w]: this rank's workgroup w;
# [SC_IQ + p * SC_MAX_REQS + r]: source p's index-q rows of request r
SC_FLAGS = 64
SC_DONE = 1024
SC_MAX_WG = 1024
SC_IQ = 2048
SC_MAX_REQS = 256
FLAG_BYTES = 12288
# device counters (int32): [CNT_SC] scorer calls
CNT_SC = 128
CNT_WORDS = 512


# ---------------------------------------------------------------------------
# Helpers. Raw rocdl / llvm / arith ops below have no typed fx equivalent in
# FlyDSL 0.5.x: the scaled fp8 MFMA with zero block scales, v_permlane*_swap,
# v_perm_b32, v_max_f32 with nnan, a system-scope atomic read and fences.
# ---------------------------------------------------------------------------
def _global_i32_ptr(addr_i64):
    """Typed global i32 pointer at a raw device address (``p[i]`` loads)."""
    ptr_ty = fx.PointerType.get(
        T.i32, address_space=fx.AddressSpace.Global, alignment=4
    )
    return fx.inttoptr(ptr_ty, fx.Int64(addr_i64))


def _bits(f):
    return fx.Float32(f).bitcast(fx.Int32)


def _as_f32(i):
    return fx.Int32(i).bitcast(fx.Float32)


def _pack8(h0, h1):
    """Two 4 x i32 halves -> the 8 x i32 operand of the fp8 16x16x128 MFMA."""
    a, b = Vec(h0), Vec(h1)
    return Vec.from_elements(
        [a[k] for k in range(4)] + [b[k] for k in range(4)], fx.Int32
    )


def _mfma_fp8_16x16x128(a8, b8, acc4):
    """``v_mfma_f32_16x16x128_f8f6f4`` (e4m3 x e4m3, f32 accumulate): the scaled
    op with formats 0 (fp8 e4m3) and zero block scales, which LLVM lowers to the
    unscaled MFMA (as ``minimax_m3_index_score``'s fp8 arm and the a8w8 GEMMs call
    it). Lane L gets D[4 * (L // 16) + i][L % 16]."""
    return Vec(
        fx.rocdl.mfma_scale_f32_16x16x128_f8f6f4(
            T.f32x4,
            [a8, b8, acc4, 0, 0, 0, fx.Int32(0), 0, fx.Int32(0)],
        )
    )


def _permlane_swap(op, d_a, d_b):
    """v_permlane{16,32}_swap (raw rocdl op; fx has no wrapper)."""
    pair_ty = _mlir_ir.Type.parse("!llvm.struct<(i32, i32)>")
    res = op(pair_ty, fx.as_ir_value(d_a), fx.as_ir_value(d_b), False, False)
    return (
        fx.Int32(_llvm.extractvalue(T.i32, res, [0])),
        fx.Int32(_llvm.extractvalue(T.i32, res, [1])),
    )


def _maxf_nn(a, b):
    """v_max_f32 with nnan (without it LLVM canonicalizes both inputs first)."""
    fm = _mlir_ir.Attribute.parse("#arith.fastmath<nnan>")
    return fx.Float32(
        _arith.MaxNumFOp(fx.as_ir_value(a), fx.as_ir_value(b), fastmath=fm).result
    )


def _xlane_max4(x):
    """Max over lanes L, L^16, L^32, L^48, broadcast to every lane."""
    a, b = _permlane_swap(_rocdl.permlane32_swap, _bits(x), _bits(x))
    m = _bits(_maxf_nn(_as_f32(a), _as_f32(b)))
    a, b = _permlane_swap(_rocdl.permlane16_swap, m, m)
    return _maxf_nn(_as_f32(a), _as_f32(b))


def _xlane_max4_pair(x, y):
    """``_xlane_max4`` of two values at once, both broadcast to every lane."""
    a, b = _permlane_swap(_rocdl.permlane32_swap, _bits(x), _bits(y))
    m = _bits(_maxf_nn(_as_f32(a), _as_f32(b)))
    a, b = _permlane_swap(_rocdl.permlane16_swap, m, m)
    big = _bits(_maxf_nn(_as_f32(a), _as_f32(b)))
    a, b = _permlane_swap(_rocdl.permlane32_swap, big, big)
    return _as_f32(a), _as_f32(b)


def _perm(hi, lo, sel):
    return fx.Int32(_rocdl.perm_b32(fx.Int32(hi), fx.Int32(lo), fx.Int32(sel)))


def _dequant8(c, t_lo, t_hi):
    """8 e2m1 codes (one dword, low nibble the even dim) with the group's table -> the
    e4m3 keys of the even dims (0, 2, 4, 6) and of the odd dims (1, 3, 5, 7)."""
    ml = _perm(t_hi, t_lo, c & fx.Int32(0x07070707))
    mh = _perm(t_hi, t_lo, (c >> 4) & fx.Int32(0x07070707))
    return ml ^ ((c << 4) & fx.Int32(0x80808080 - (1 << 32))), mh ^ (
        c & fx.Int32(0x80808080 - (1 << 32))
    )


def _gptr(addr):
    return fx.inttoptr(
        fx.PointerType.get(T.i32, address_space=fx.AddressSpace.Global, alignment=4),
        fx.Int64(addr),
    )


def _flag_read(addr):
    """A volatile monotonic system-scope load of a flag word (never hoisted out
    of a spin loop; lowers to ``global_load_dword ... sc0 sc1``). Not an atomic
    add of 0: LLVM used to fold that into this load, newer FlyDSL/LLVM (0.5.5)
    keep it a system-scope RMW, which serialized the pollers (split4 9-14 us
    slower per call at 32-64 requests)."""
    return fx.Int32(
        fx.generic_load(
            _gptr(addr),
            volatile=True,
            memory_order=fx.AtomicOrdering.Monotonic,
            syncscope="",
        )
    )


# Polls of a flag after which a wait is given up: a peer will not make the
# matching call (ranks that disagree on the route, the request count or the call
# order). The kernel then traps, so the dispatch fails with an error instead of
# hanging the four GPUs. A poll is a system-scope atomic on uncached memory (about
# a microsecond), so this is minutes; a served call polls a handful of times. A
# register count, not the device timer: reading the timer in the polls slowed the
# served calls.
MAX_POLLS = 1 << 27


@ASTRewriter.transform
def _trap_after(polls):
    """``s_trap 2`` (what llvm.trap lowers to; aborts the dispatch; FlyDSL has no
    trap API) once ``polls`` reaches MAX_POLLS."""
    if polls >= fx.Int32(MAX_POLLS):
        _llvm.InlineAsmOp(None, [], "s_trap 2", "", has_side_effects=True)


def _sel4(p, a0, a1, a2, a3):
    return (p == 0).select(a0, (p == 1).select(a1, (p == 2).select(a2, a3)))


# grid by rows per request and request count (graphs fix both): from amd-kernels'
# benchmarks/indexer benchmark_rank_owned.py sweeps (4 GPUs, MI355X), not part of aiter
GRID_SMALL, GRID = 512, 1024
GRID_SMALL_REQS = 32
GRID_BY_QL = {4: ((40, 512), (64, 768))}


def grid_for(num_reqs: int, ql: int) -> int:
    """The scorer's grid for ``num_reqs`` requests of ``ql`` rows."""
    for reqs, grid in GRID_BY_QL.get(ql, ((GRID_SMALL_REQS, GRID_SMALL),)):
        if num_reqs <= reqs:
            return grid
    return GRID


NW = 4  # waves per workgroup: quarter w of every run
QD = CP_CH // NW  # blocks per quarter
WIN = 64  # pages per block-table window (one VGPR)
MAX_REQS = 64 * NW  # one request per thread in the prefix sum
MAX_QL = 8  # rows per request (1 + draft length): two 16-column MFMA groups
HEADS = 4
CHUNK = WORLD * CP_CH  # blocks per chunk: one run of every rank
SC1 = 0x10  # load cache policy: coherent across the XCDs' L2s
# units of 4 blocks (one page per wave) up to this many: more workgroups shorten a wave's page chain; above it their
# 16 B peer stores lose (M 8 at 32K 17.2 -> 13.3 us; 512 units at 512K +6.5%)
UNIT_MAX = 208
# half runs (8 blocks: two pages per wave, 32 B peer stores) above UNIT_MAX up to this many: twice the busy
# workgroups of whole runs, whose one page chain per wave is twice as long (100K, 8 requests: 15.6 -> 12.5 us)
HALF_MAX = 400
TK_MAX_ROWS = 128  # fused top-16 rows: one resident spinning selector each
MARKER = 0x7FA5A5A5  # a signaling NaN: no scorer arithmetic writes it


def _uni(x):
    return fx.Int32(fx.rocdl.readfirstlane(T.i32, fx.Int32(x)))


def _min(a, b):
    return (a < b).select(a, b)


def _max(a, b):
    return (a > b).select(a, b)


def _wave_scan(x, lane, steps):
    """Inclusive prefix sum through the first 2**steps lanes."""
    for d in range_constexpr(steps):
        y = fx.Int32(fx.rocdl.ds_bpermute(T.i32, (lane - (1 << d)) * 4, x))
        x = x + (lane >= (1 << d)).select(y, fx.Int32(0))
    return x


def compile_score_push(ql: int, small: bool, topk: bool = False, pins: bool = False):
    """``ql`` rows per request (1 .. MAX_QL). ``small``: at most 32 requests; one wave
    builds their prefixes. ``topk``: the fused top-16; ``pins``: its init / local
    pins are live."""
    assert 1 <= ql <= MAX_QL, ql
    assert topk or not pins
    QL = ql
    NR = 32 if small else MAX_REQS
    NR_LOG = NR.bit_length() - 1
    NG = (HEADS * QL + 15) // 16  # 16-column MFMA groups
    TOPK, PINS = topk, pins
    if topk:
        name = f"minimax_m3_index_score_split4_top16_d128_p128_r{HEADS * QL}h4"
        name += "_pins" if pins else ""
    else:
        name = f"minimax_m3_index_score_split4_push_d128_p128_r{HEADS * QL}h4"
    if small:
        name += "_n32"

    @fx.struct
    class Shared:
        lut: fx.Array[
            fx.Int32, 512, 16
        ]  # per scale byte: keys of magnitudes 0..3, 4..7
        # [run % 2][group][col][quarter]
        stage: fx.Array[fx.Int32, 2 * NG * 16 * NW * QD, 16]
        incl: fx.Array[fx.Int32, NR]  # inclusive prefix of the run counts
        seq: fx.Array[fx.Int32, NR]
        wsum: fx.Array[fx.Int32, NW]
        if topk:
            # the fused selection's candidates, running top 16 and scratch
            cand: fx.Array[fx.Int32, CAND_DWORDS, 16]
            sel: fx.Array[fx.Int32, SEL_DWORDS, 16]
            tmp: fx.Array[fx.Int32, TMP_DWORDS, 16]

    @flyc.kernel(name=name, known_block_size=[64 * NW, 1, 1])
    def kernel(
        arg_iq: fx.Int64,  # this rank's head: [num_reqs * QL, 128] e4m3
        arg_kv: fx.Int64,  # NVFP4 index pages [num_blocks, 128, 72] u8
        arg_lut: fx.Int64,  # nvfp4_e4m3_lut [256] i64
        arg_d0: fx.Int64,  # head h's scores [rows, S] fp32 (rank h's receive buffer)
        arg_d1: fx.Int64,
        arg_d2: fx.Int64,
        arg_d3: fx.Int64,
        arg_bt: fx.Int64,  # block table [num_reqs, >= max_blocks] i32
        arg_seq: fx.Int64,  # seq_lens [num_reqs] i32
        arg_cnt: fx.Int64,  # device counters (split4.kernel.CNT_*)
        arg_f0: fx.Int64,  # rank p's flag words
        arg_f1: fx.Int64,
        arg_f2: fx.Int64,
        arg_f3: fx.Int64,
        arg_q0: fx.Int64,  # rank p's index-q receive buffer [4, rmax, 128] e4m3
        arg_q1: fx.Int64,
        arg_q2: fx.Int64,
        arg_q3: fx.Int64,
        i32_rmax: fx.Int32,
        i64_page_stride: fx.Int64,  # bytes between pages
        i32_s: fx.Int32,  # score row stride (elements)
        i64_d_bytes: fx.Int64,
        i32_bt_stride: fx.Int32,
        i64_bt_bytes: fx.Int64,
        i32_num_reqs: fx.Int32,
        i32_me: fx.Int32,
        i32_nwg: fx.Int32,  # workgroups (the grid)
        arg_topk: fx.Int64,  # topk: this head's ids [rows, 16] i32 (row stride below)
        i64_t_row: fx.Int64,
        i32_tk_width: fx.Int32,  # topk: readable blocks of a score row (multiple of 64)
        i32_scale: fx.Int32,  # topk: the score scale's fp32 bits (after the max)
        i32_init: fx.Int32,  # topk with pins: leading / trailing blocks forced in
        i32_local: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        tx, pid = fx.thread_idx.x, fx.block_idx.x
        lane = tx % 64
        wave = _uni(tx // 64)
        col, kl = lane % 16, lane // 16
        st_qoff = col // HEADS  # this lane's column of group g: row 4 g + st_qoff
        st_head = col % HEADS  # of head st_head
        incl_l, seq_l = smem.incl.ptr, smem.seq.ptr

        # this call's count (sc1: coherent across the XCDs' L2s)
        cr = buffer_ops.create_buffer_resource_from_addr(
            arg_cnt, num_records_bytes=CNT_WORDS * 4
        )
        calls = (
            _uni(
                buffer_ops.buffer_load(
                    cr, CNT_SC, vec_width=1, dtype=fx.Int32, cache_modifier=SC1
                )
            )
            + 1
        )
        zero = fx.Int32(0)

        def lag(f):
            """How far flag value ``f`` trails this call, wrap-safe: the int32
            difference (two's complement), negative while the flag is behind. The
            epoch is an int32 that wraps after 2^31 calls; comparing values
            (``f < calls``) would accept stale flags there, a difference does
            not as long as no flag is 2^31 calls old."""
            return f - calls

        btr = buffer_ops.create_buffer_resource_from_addr(
            arg_bt, num_records_bytes=i64_bt_bytes
        )
        qbytes = fx.Int64(i32_rmax) * (HEADS * D)
        qs = (arg_q0, arg_q1, arg_q2, arg_q3)
        fs = (arg_f0, arg_f1, arg_f2, arg_f3)
        mine = _sel4(i32_me, arg_f0, arg_f1, arg_f2, arg_f3)
        qr = buffer_ops.create_buffer_resource_from_addr(
            _sel4(i32_me, arg_q0, arg_q1, arg_q2, arg_q3), num_records_bytes=qbytes
        )
        drs = [
            buffer_ops.create_buffer_resource_from_addr(
                d, num_records_bytes=i64_d_bytes
            )
            for d in (arg_d0, arg_d1, arg_d2, arg_d3)
        ]

        # e4m3 table; per request its runs of this rank, prefix-summed
        lut_g = _global_i32_ptr(arg_lut)
        lut_l = smem.lut.ptr
        for i in range_constexpr(2):
            lut_l[tx * 2 + i] = fx.Int32(lut_g[tx * 2 + i])
        r_ok = tx < i32_num_reqs
        seq_t = fx.Int32(_global_i32_ptr(arg_seq)[r_ok.select(tx, fx.Int32(0))])
        seq_t = r_ok.select(seq_t, fx.Int32(0))
        # this rank's index-q rows of requests pid, pid + nwg, ... to every rank
        # (slot me); the flags follow once the stores are done (before the pages)
        ir = buffer_ops.create_buffer_resource_from_addr(
            arg_iq, num_records_bytes=fx.Int64(i32_num_reqs) * (QL * D)
        )
        rs = pid
        while (wave == 0) & (rs < i32_num_reqs):
            v = buffer_ops.buffer_load(
                ir,
                (rs * QL * D + lane * 16) // 4,
                vec_width=4,
                dtype=fx.Int32,
                mask=lane < QL * D // 16,
            )
            for p in range_constexpr(WORLD):
                buffer_ops.buffer_store(
                    v,
                    buffer_ops.create_buffer_resource_from_addr(
                        qs[p], num_records_bytes=qbytes
                    ),
                    ((i32_me * i32_rmax + rs * QL) * D + lane * 16) // 4,
                    mask=lane < QL * D // 16,
                    cache_modifier=SYS,
                )
            rs = rs + i32_nwg
        nb_t = (seq_t + (BLK - 1)) // BLK
        runs_t = (nb_t > i32_me).select(
            (nb_t - i32_me + (CHUNK - 1)) // CHUNK, fx.Int32(0)
        )
        x = _wave_scan(runs_t, lane, min(NR_LOG, 6))
        if const_expr(small):
            # One wave holds all request prefixes. Other waves join the single
            # barrier before they read them; no cross-wave prefix stage.
            if tx < NR:
                seq_l[tx] = seq_t
                incl_l[tx] = x
            fx.gpu.barrier()
        else:
            if lane == 63:
                smem.wsum.ptr[wave] = x
            seq_l[tx] = seq_t
            fx.gpu.barrier()
            for w in range_constexpr(NW - 1):
                x = x + (wave > w).select(fx.Int32(smem.wsum.ptr[w]), fx.Int32(0))
            incl_l[tx] = x
            fx.gpu.barrier()

        # this workgroup's items: pid, pid + grid, ... (the busy workgroups stay the first ones, one per CU; a
        # contiguous split spreads them and stacks some CUs: 16 requests 15.0 -> 18.5 us)
        total = _uni(incl_l[NR - 1])
        unit = total * NW <= UNIT_MAX
        # half runs (2 pages per wave) up to HALF_MAX of them: between the unit split and whole runs
        half = total * 2 <= HALF_MAX

        lut8 = fx.logical_divide(
            fx.make_view(
                fx.recast_iter(fx.Int32, smem.lut.ptr), fx.make_layout(512, 1)
            ),
            fx.make_layout(2, 1),
        )
        lut_atom = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Int32)
        stage16 = fx.logical_divide(
            fx.make_view(
                fx.recast_iter(fx.Int32, smem.stage.ptr),
                fx.make_layout(2 * NG * 16 * NW * QD, 1),
            ),
            fx.make_layout(4, 1),
        )
        atom16 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
        stage8 = fx.logical_divide(
            fx.make_view(
                fx.recast_iter(fx.Int32, smem.stage.ptr),
                fx.make_layout(2 * NG * 16 * NW * QD, 1),
            ),
            fx.make_layout(2, 1),
        )
        atom8 = fx.make_copy_atom(fx.UniversalCopy64b(), fx.Int32)
        stage4 = fx.logical_divide(
            fx.make_view(
                fx.recast_iter(fx.Int32, smem.stage.ptr),
                fx.make_layout(2 * NG * 16 * NW * QD, 1),
            ),
            fx.make_layout(1, 1),
        )
        atom4 = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Int32)

        def lut_load(sbyte):
            r = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)
            fx.copy(lut_atom, fx.slice(lut8, (None, sbyte)), r)
            v = Vec(r.load())
            return fx.Int32(v[0]), fx.Int32(v[1])

        code_off = (col * 64 + kl * 16) // 4  # dwords
        # token col's group scales 2 kl, 2 kl + 1: half kl % 2 of a dword (a u16
        # load gets its sign extension folded through the loop phi, which waits
        # for the whole next page at the loop head)
        scale_off = col * 2 + kl // 2  # dwords
        # v_perm selectors: scale byte 2 (kl % 2) (+ 1) of the dword, zeros above
        scale_sel = (kl % 2) * 2 + 0x0C0C0C00

        def page_rsrc(page):
            return buffer_ops.create_buffer_resource_from_addr(
                arg_kv + fx.Int64(page) * i64_page_stride, num_records_bytes=PAGE_BYTES
            )

        def load_tile(kr, ok, t):
            """Tile t of a page: this lane's 16 B of codes (token 16 t + col, dims
            32 kl ..) and its group scales; ok false: no memory access"""
            c = Vec(
                buffer_ops.buffer_load(
                    kr,
                    code_off,
                    vec_width=4,
                    dtype=fx.Int32,
                    mask=ok,
                    soffset_bytes=t * 1024,
                    cache_modifier=NT,
                )
            )
            sc = fx.Int32(
                buffer_ops.buffer_load(
                    kr,
                    scale_off,
                    vec_width=1,
                    dtype=fx.Int32,
                    mask=ok,
                    soffset_bytes=PAGE_CODES + t * 128,
                    cache_modifier=NT,
                )
            )
            return c, sc

        def dequant_tile(c, sc):
            """The A fragment of a tile (e4m3 keys, even dims then odd dims per 8)"""
            t0 = lut_load(_perm(sc, sc, scale_sel))
            t1 = lut_load(_perm(sc, sc, scale_sel + 1))
            f = []
            for e in range_constexpr(4):
                lo, hi = _dequant8(fx.Int32(Vec(c)[e]), *(t0 if e < 2 else t1))
                f += [lo, hi]
            return Vec.from_elements(f, fx.Int32)

        # rows past QL in the last group: no Q load, no store
        row_ok = [4 * g + st_qoff < QL for g in range_constexpr(NG)]

        def q_load(r, ok):
            """Per group this lane's 32 B of Q (row r * QL + 4 g + st_qoff, head
            st_head, dims 32 kl ..), raw"""
            out = []
            for g in range_constexpr(NG):
                off = (
                    (st_head * i32_rmax + r * QL + 4 * g + st_qoff) * D + kl * 32
                ) // 4
                okg = ok
                if const_expr(4 * g + 4 > QL):
                    okg = ok & row_ok[g]
                for hf in range_constexpr(2):
                    out.append(
                        Vec(
                            buffer_ops.buffer_load(
                                qr, off + hf * 4, vec_width=4, dtype=fx.Int32, mask=okg
                            )
                        )
                    )
            return out

        def q_frag(a, b):
            """B operand: the 32 B in the key's dim order (even dims, odd dims per 8)"""
            halves = []
            for v in (a, b):
                d = [fx.Int32(Vec(v)[e]) for e in range_constexpr(4)]
                halves.append(
                    Vec.from_elements(
                        [
                            _perm(d[1], d[0], PERM_EVEN),
                            _perm(d[1], d[0], PERM_ODD),
                            _perm(d[3], d[2], PERM_EVEN),
                            _perm(d[3], d[2], PERM_ODD),
                        ],
                        fx.Int32,
                    )
                )
            return _pack8(halves[0], halves[1])

        zero4 = fx.Vector.filled(4, 0.0, fx.Float32)
        neg_inf = fx.Float32(float("-inf"))
        scale = _as_f32(i32_scale)

        def reduce(v, t, run, masked, lim):
            for e in range_constexpr(4):
                x = v[e]
                if const_expr(masked):
                    x = (lim >= t * 16 + e).select(x, neg_inf)
                run = _maxf_nn(run, x)
            return run

        def page_pass(cs, ss, qf0, qf1, krn, okn, masked, lim):
            """Per group the max over the page's tokens of this lane's column; tile
            t of the next page loads into tile t's freed registers (the barriers
            keep LLVM from hoisting the loads, which copies the carried registers
            and waits at the latch). Only the reduction depends on the causal
            mask: a branch around the loads lets LLVM hoist every tile's dequant
            out of it."""
            accs = []
            nxt = []
            for t in range_constexpr(MT):
                f = dequant_tile(cs[t], ss[t])
                nxt.append(load_tile(krn, okn, t))
                if const_expr(NG == 2):
                    accs.append(
                        [
                            _mfma_fp8_16x16x128(f, qf0, zero4),
                            _mfma_fp8_16x16x128(f, qf1, zero4),
                        ]
                    )
                else:
                    accs.append([_mfma_fp8_16x16x128(f, qf0, zero4)])
                fx.rocdl.sched_barrier(0)
            mx0 = neg_inf
            mx1 = neg_inf
            if masked:
                run0 = neg_inf
                run1 = neg_inf
                for t in range_constexpr(MT):
                    run0 = reduce(accs[t][0], t, run0, True, lim)
                    if const_expr(NG == 2):
                        run1 = reduce(accs[t][1], t, run1, True, lim + 4)
                if const_expr(NG == 2):
                    mx0, mx1 = _xlane_max4_pair(run0, run1)
                else:
                    mx0 = _xlane_max4(run0)
            else:
                run0 = neg_inf
                run1 = neg_inf
                for t in range_constexpr(MT):
                    run0 = reduce(accs[t][0], t, run0, False, None)
                    if const_expr(NG == 2):
                        run1 = reduce(accs[t][1], t, run1, False, None)
                if const_expr(NG == 2):
                    mx0, mx1 = _xlane_max4_pair(run0, run1)
                else:
                    mx0 = _xlane_max4(run0)
            return mx0, mx1, nxt

        fx.rocdl.s_waitcnt(vmcnt=0)
        rs = pid
        while (wave == 0) & (rs < i32_num_reqs):
            for p in range_constexpr(WORLD):
                buffer_ops.buffer_store(
                    calls,
                    buffer_ops.create_buffer_resource_from_addr(
                        fs[p], num_records_bytes=FLAG_BYTES
                    ),
                    SC_IQ + i32_me * SC_MAX_REQS + rs,
                    mask=lane == 0,
                    cache_modifier=SYS,
                )
            rs = rs + i32_nwg

        def scan(MODE):
            """The pages of this workgroup's items: units (``MODE`` 2: a quarter of
            a run, wave w its block w), halves (``MODE`` 1: half a run, wave w its
            blocks 2 w, 2 w + 1) or runs (``MODE`` 0: wave w its quarter w)."""
            UNIT = MODE == 2
            HALF = MODE == 1
            qdv = 1 if UNIT else (2 if HALF else QD)  # pages per item and wave
            qsh = qdv.bit_length() - 1
            items = total * (QD // qdv)
            nitems = (pid < items).select((items - pid + i32_nwg - 1) // i32_nwg, 0)
            nslots = nitems * qdv  # pages of this wave
            w0 = fx.Int32(0)
            while w0 < nslots:
                # the window's pages, one per lane: page s is item pid + (s / qdv) *
                # grid's: a run's block 4 w + s % 4, half h's block 8 h + 2 w + s % 2
                # (run k = item / 2), or unit u's block 4 u + w (run k = item / 4),
                # of request rj (binary search in the prefix)
                s = w0 + lane
                it = pid + (s >> qsh) * i32_nwg
                k = it >> (2 - qsh)
                rj = fx.Int32(0)
                for bs in range_constexpr(NR_LOG):
                    step = NR >> (bs + 1)
                    rj = (fx.Int32(incl_l[rj + step - 1]) <= k).select(rj + step, rj)
                valid = s < nslots
                rj = valid.select(rj, fx.Int32(0))
                excl = (rj > 0).select(fx.Int32(incl_l[_max(rj - 1, 0)]), fx.Int32(0))
                seqj = fx.Int32(seq_l[rj])
                nblkj = (seqj + (BLK - 1)) // BLK
                if const_expr(UNIT):
                    in_run = (it & 3) * NW + wave
                elif const_expr(HALF):
                    in_run = (it & 1) * (2 * NW) + wave * 2 + (s & 1)
                else:
                    in_run = wave * QD + (s & 3)
                bj = (k - excl) * CHUNK + in_run * WORLD + i32_me
                need = valid & (bj < nblkj)
                pgj = fx.Int32(
                    buffer_ops.buffer_load(
                        btr,
                        need.select(rj * i32_bt_stride + bj, fx.Int32(0)),
                        vec_width=1,
                        dtype=fx.Int32,
                    )
                )
                pgj = need.select(pgj, fx.Int32(-1))
                n = _min(nslots - w0, WIN)

                p_0 = fx.Int32(fx.rocdl.readlane(T.i32, pgj, 0))
                r_0 = fx.Int32(fx.rocdl.readlane(T.i32, rj, 0))
                ok0 = p_0 >= 0
                kr0 = page_rsrc(ok0.select(p_0, fx.Int32(0)))
                fx.rocdl.sched_barrier(0)
                c0, s0 = load_tile(kr0, ok0, 0)
                fx.rocdl.sched_barrier(0)
                c1, s1 = load_tile(kr0, ok0, 1)
                fx.rocdl.sched_barrier(0)
                c2, s2 = load_tile(kr0, ok0, 2)
                fx.rocdl.sched_barrier(0)
                c3, s3 = load_tile(kr0, ok0, 3)
                fx.rocdl.sched_barrier(0)
                c4, s4 = load_tile(kr0, ok0, 4)
                fx.rocdl.sched_barrier(0)
                c5, s5 = load_tile(kr0, ok0, 5)
                fx.rocdl.sched_barrier(0)
                c6, s6 = load_tile(kr0, ok0, 6)
                fx.rocdl.sched_barrier(0)
                c7, s7 = load_tile(kr0, ok0, 7)
                fx.rocdl.sched_barrier(0)
                # the window's requests' index-q rows from every rank: lane i polls
                # source i % 4 of its page's request (lanes 4 m .. 4 m + 3: run m);
                # a unit (half) is one (two) slot(s), so its lane polls all four sources
                want = lane < n
                word = mine + fx.Int64(
                    (SC_IQ + (lane % WORLD if MODE == 0 else 0) * SC_MAX_REQS + rj) * 4
                )

                def poll(word=word):
                    lo = lag(_flag_read(word))
                    if const_expr(MODE != 0):
                        for p in range_constexpr(1, WORLD):
                            lo = _min(
                                lo,
                                lag(_flag_read(word + fx.Int64(p * SC_MAX_REQS * 4))),
                            )
                    return lo

                f = zero
                if want:
                    f = poll()
                polls = fx.Int32(0)
                while fx.Int64(fx.rocdl.ballot(T.i64, want & (f < zero))) != 0:
                    if want & (f < zero):
                        f = poll()
                    polls = polls + 1
                    _trap_after(polls)
                qr0 = q_load(r_0, n > 0)
                # the loop head merges this path with the back edge: nothing pending
                fx.rocdl.s_waitcnt(vmcnt=0)
                qa0, qb0 = qr0[0], qr0[1]
                qa1, qb1 = qr0[-2], qr0[-1]
                qf0 = q_frag(qa0, qb0)
                qf1 = qf0
                if const_expr(NG == 2):
                    qf1 = q_frag(qa1, qb1)
                qna0, qnb0, qna1, qnb1 = qa0, qb0, qa1, qb1
                sw = n < 0  # false: Q of the next page already loaded
                v00 = neg_inf
                v01 = neg_inf
                v02 = neg_inf
                v03 = neg_inf
                v10 = neg_inf
                v11 = neg_inf
                v12 = neg_inf
                v13 = neg_inf
                j = fx.Int32(0)
                while j < n:
                    r = fx.Int32(fx.rocdl.readlane(T.i32, rj, j))
                    b = fx.Int32(fx.rocdl.readlane(T.i32, bj, j))
                    seq = fx.Int32(fx.rocdl.readlane(T.i32, seqj, j))
                    if sw:
                        qf0 = q_frag(qna0, qnb0)
                        if const_expr(NG == 2):
                            qf1 = q_frag(qna1, qnb1)
                    jn = j + 1
                    okj = jn < n
                    jc = okj.select(jn, fx.Int32(0))
                    pgn = fx.Int32(fx.rocdl.readlane(T.i32, pgj, jc))
                    rn = fx.Int32(fx.rocdl.readlane(T.i32, rj, jc))
                    okn = okj & (pgn >= 0)
                    krn = page_rsrc(okn.select(pgn, fx.Int32(0)))
                    sw = okj & (rn != r)
                    qrn = q_load(rn, sw)
                    qna0, qnb0 = qrn[0], qrn[1]
                    if const_expr(NG == 2):
                        qna1, qnb1 = qrn[2], qrn[3]
                    fx.rocdl.sched_barrier(0)
                    res = page_pass(
                        (c0, c1, c2, c3, c4, c5, c6, c7),
                        (s0, s1, s2, s3, s4, s5, s6, s7),
                        qf0,
                        qf1,
                        krn,
                        okn,
                        b * BLK + (BLK - 1) > seq - QL,
                        seq - QL + st_qoff - b * BLK - kl * 4,
                    )
                    c0, s0 = res[2][0]
                    c1, s1 = res[2][1]
                    c2, s2 = res[2][2]
                    c3, s3 = res[2][3]
                    c4, s4 = res[2][4]
                    c5, s5 = res[2][5]
                    c6, s6 = res[2][6]
                    c7, s7 = res[2][7]
                    e = fx.Int32(0) if UNIT else (w0 + j) & (qdv - 1)
                    ov0 = res[0]
                    if const_expr(TOPK):
                        # the restore's fp32 product, applied before the push
                        ov0 = ov0 * scale
                    v00 = (e == 0).select(ov0, v00)
                    v01 = (e == 1).select(ov0, v01)
                    v02 = (e == 2).select(ov0, v02)
                    v03 = (e == 3).select(ov0, v03)
                    if const_expr(NG == 2):
                        ov1 = res[1]
                        if const_expr(TOPK):
                            ov1 = ov1 * scale
                        v10 = (e == 0).select(ov1, v10)
                        v11 = (e == 1).select(ov1, v11)
                        v12 = (e == 2).select(ov1, v12)
                        v13 = (e == 3).select(ov1, v13)
                    done = (j >= 0) if UNIT else (e == qdv - 1)
                    if done:
                        # the item's pages meet in LDS ([slot][group][col][wave]: a
                        # unit's 4 B, a half's 8 B or a run quarter's 16 B per wave);
                        # wave m % NW stores 16 B per lane: a unit's 4 blocks (lanes
                        # kl 0), quarter kl of the half (lanes kl 0, 1) or of the run
                        m = (w0 + j) >> qsh
                        slot = m % 2
                        vsets = [[v00, v01, v02, v03], [v10, v11, v12, v13]]
                        if kl == 0:
                            for g in range_constexpr(NG):
                                base = ((slot * NG + g) * 16 + col) * NW + wave
                                if const_expr(UNIT):
                                    val = fx.make_rmem_tensor(
                                        fx.make_layout(1, 1), fx.Int32
                                    )
                                    val.store(
                                        Vec.from_elements(
                                            [_bits(vsets[g][0])], fx.Int32
                                        )
                                    )
                                    fx.copy(atom4, val, fx.slice(stage4, (None, base)))
                                elif const_expr(HALF):
                                    val = fx.make_rmem_tensor(
                                        fx.make_layout(2, 1), fx.Int32
                                    )
                                    val.store(
                                        Vec.from_elements(
                                            [_bits(vsets[g][0]), _bits(vsets[g][1])],
                                            fx.Int32,
                                        )
                                    )
                                    fx.copy(atom8, val, fx.slice(stage8, (None, base)))
                                else:
                                    val = fx.make_rmem_tensor(
                                        fx.make_layout(4, 1), fx.Int32
                                    )
                                    val.store(
                                        Vec.from_elements(
                                            [_bits(vv) for vv in vsets[g]], fx.Int32
                                        )
                                    )
                                    fx.copy(
                                        atom16, val, fx.slice(stage16, (None, base))
                                    )
                        if const_expr(MODE != 0):
                            fx.rocdl.s_waitcnt(lgkmcnt=0)
                        fx.gpu.barrier()
                        if wave == m % NW:
                            # the 16 B's 4-block group within this rank's 16 of
                            # the chunk
                            if const_expr(UNIT):
                                qsel = (b % CHUNK) // (NW * WORLD)
                            elif const_expr(HALF):
                                qsel = ((b % CHUNK) // (2 * NW * WORLD)) * 2 + (kl & 1)
                            else:
                                qsel = kl
                            for g in range_constexpr(NG):
                                base = (slot * NG + g) * 16 + col
                                got = fx.make_rmem_tensor(
                                    fx.make_layout(4, 1), fx.Int32
                                )
                                fx.copy(
                                    atom16,
                                    fx.slice(
                                        stage16,
                                        (
                                            None,
                                            (
                                                base
                                                if UNIT
                                                else (
                                                    base * 2 + (kl & 1)
                                                    if HALF
                                                    else base * NW + kl
                                                )
                                            ),
                                        ),
                                    ),
                                    got,
                                )
                                off = (
                                    (r * QL + 4 * g + st_qoff) * i32_s
                                    + (b - b % CHUNK)
                                    + i32_me * CP_CH
                                    + qsel * 4
                                )
                                for h in range_constexpr(HEADS):
                                    if const_expr(UNIT):
                                        ok_h = (st_head == h) & (kl == 0)
                                    elif const_expr(HALF):
                                        ok_h = (st_head == h) & (kl < 2)
                                    else:
                                        ok_h = st_head == h
                                    if const_expr(4 * g + 4 > QL):
                                        ok_h = ok_h & row_ok[g]
                                    buffer_ops.buffer_store(
                                        got.load(),
                                        drs[h],
                                        off,
                                        mask=ok_h,
                                        cache_modifier=SYS,
                                    )
                    j = jn
                w0 = w0 + WIN

        # one code path per split (selects in the page loop cost run calls ~1%)
        if unit:
            scan(2)
        else:
            if half:
                scan(1)
            else:
                scan(0)

        # Every global write of the workgroup is an sc0 sc1 store, visible system-wide once drained (a system release
        # per workgroup writes back L2 every time: 512 workgroups +45 us). The last workgroup (dispatched last, so
        # its spinning cannot starve the others) collects the done words, signals every rank and waits for the four.
        fx.rocdl.s_waitcnt(vmcnt=0)
        fx.gpu.barrier()
        own = buffer_ops.create_buffer_resource_from_addr(
            mine, num_records_bytes=FLAG_BYTES
        )
        buffer_ops.buffer_store(
            calls, own, SC_DONE + pid, mask=tx == 0, cache_modifier=SYS
        )

        def collect():
            """Every done word of this rank: thread t polls words t, t + 256, ... in one round trip per poll."""

            def done_min():
                lo = zero
                for i in range_constexpr(SC_MAX_WG // (64 * NW)):
                    w = tx + i * 64 * NW
                    f = _flag_read(
                        mine + fx.Int64((SC_DONE + _min(w, SC_MAX_WG - 1)) * 4)
                    )
                    lo = _min(lo, (w < i32_nwg).select(lag(f), zero))
                return lo

            lo = done_min()
            polls = fx.Int32(0)
            while fx.Int64(fx.rocdl.ballot(T.i64, lo < zero)) != 0:
                lo = done_min()
                polls = polls + 1
                _trap_after(polls)
            fx.gpu.barrier()

        def collect_and_signal():
            """The last workgroup: every done word of this rank, then this rank's
            flag on every rank."""

            collect()
            # workgroup scope: every byte a peer reads (index-q rows, scores, done words) went out as an sc0 sc1
            # store drained before its done word, so a system release (an L2 writeback) guards no data
            _llvm.FenceOp(_llvm.AtomicOrdering.release, syncscope="workgroup")
            for p in range_constexpr(WORLD):
                fr = buffer_ops.create_buffer_resource_from_addr(
                    fs[p], num_records_bytes=FLAG_BYTES
                )
                buffer_ops.buffer_store(
                    calls, fr, SC_FLAGS + i32_me, mask=tx == 0, cache_modifier=SYS
                )
            buffer_ops.buffer_store(calls, cr, CNT_SC, mask=tx == 0, cache_modifier=SYS)

        def wait_all():
            """Every rank's flag: this rank's receive buffer is complete."""
            if tx < WORLD:
                f = lag(_flag_read(mine + fx.Int64((SC_FLAGS + tx) * 4)))
                polls = fx.Int32(0)
                while f < zero:
                    f = lag(_flag_read(mine + fx.Int64((SC_FLAGS + tx) * 4)))
                    polls = polls + 1
                    _trap_after(polls)
            fx.gpu.barrier()
            # workgroup scope: the receive buffer is uncached memory, no stale L2 lines to invalidate
            _llvm.FenceOp(_llvm.AtomicOrdering.acquire, syncscope="workgroup")

        # a row's score words: thread tx reads 16 B (positions 4 q .. 4 q + 3) of
        # quad q = tx, tx + 256, ...; the four are rank (tx % 16) // 4's slots of
        # their chunk
        src = (tx % 16) // 4

        def wait_row(row, nb):
            """Spin until no word the request's pushes write (rank p: its slots of
            chunks < cdiv(nb - p, 64)) holds MARKER. Bounded: a sweep counts its
            loads as polls."""
            chunks = (nb + 63) // 64
            src_chunks = (nb > src).select((nb - src + 63) // 64, zero)
            # sc0 sc1 loads; the fence below keeps them in the loop (gfx950 ISA)
            rr = ptr_buf_tensor(
                row,
                fx.Int32,
                unit_elems=4,
                num_records_bytes=fx.Int64(chunks) * 256,
            )
            per_sweep = _max((chunks * 16 + (64 * NW - 1)) // (64 * NW), fx.Int32(1))
            wsum = smem.wsum.ptr
            miss = fx.Int32(1)
            polls = fx.Int32(0)
            while miss != 0:
                m = zero
                qi = fx.Int32(tx)
                while qi < chunks * 16:
                    v = Vec(
                        buf_copy_load(
                            rr, qi, fx.Int32, unit_elems=4, cache_modifier=SYS
                        )
                    )
                    for e in range_constexpr(4):
                        hole = (fx.Int32(v[e]) == fx.Int32(MARKER)) & (
                            qi // 16 < src_chunks
                        )
                        m = m | hole.select(fx.Int32(1), zero)
                    qi = qi + 64 * NW
                # raw ballot: FlyDSL 0.5.5 has no typed wave vote (fx.gpu offers
                # only shuffles, a VGPR result); lowers to one v_cmp into an SGPR pair
                any_w = fx.Int64(fx.rocdl.ballot(T.i64, m != 0)) != 0
                if lane == 0:
                    wsum[wave] = any_w.select(fx.Int32(1), zero)
                # the fence keeps the loads in the loop (FlyDSL's typed fence)
                fx.memory_fence(
                    syncscope="workgroup", ordering=fx.AtomicOrdering.AcqRel
                )
                fx.gpu.barrier()
                miss = (
                    fx.Int32(wsum[0])
                    | fx.Int32(wsum[1])
                    | fx.Int32(wsum[2])
                    | fx.Int32(wsum[3])
                )
                fx.gpu.barrier()
                polls = polls + per_sweep
                _trap_after(polls)

        def reset_row(row, nb):
            """MARKER over the row's words of every chunk its request's pushes can
            write (chunks < cdiv(nb, 64))."""
            n4 = ((nb + 63) // 64) * 16
            rr = ptr_buf_tensor(
                row, fx.Int32, unit_elems=4, num_records_bytes=fx.Int64(n4) * 16
            )
            mk = Vec.from_elements([fx.Int32(MARKER)] * 4, fx.Int32)
            qi = fx.Int32(tx)
            while qi < n4:
                buf_copy_store(rr, qi, mk, fx.Int32, unit_elems=4, cache_modifier=SYS)
                qi = qi + 64 * NW

        if const_expr(TOPK):
            # the last min(rows, grid - 1) workgroups select, one row each; the
            # one before them collects the done words, raises this rank's flags
            # (nobody waits on them here, but an unfused call's wrap-safe wait
            # needs them current) and bumps the call count
            rows = i32_num_reqs * QL
            ktk = _min(i32_nwg - 1, rows)
            first = i32_nwg - ktk
            if pid == first - 1:
                collect_and_signal()
            if pid >= first:
                t = pid - first
                while t < rows:
                    seq = fx.Int32(seq_l[t // QL])
                    # the row's live blocks, as the attention counts them
                    kv0 = seq - QL + t % QL + 1
                    nblk = _min(
                        ((kv0 < 0).select(zero, kv0) + (BLK - 1)) // BLK, i32_tk_width
                    )
                    row = _sel4(i32_me, arg_d0, arg_d1, arg_d2, arg_d3) + fx.Int64(
                        t
                    ) * fx.Int64(i32_s) * fx.Int64(4)
                    # a context past the score bound never reaches the next row
                    nb = _min((seq + (BLK - 1)) // BLK, i32_tk_width)
                    wait_row(row, nb)
                    pre = first_window(tx, row, i32_tk_width, True)
                    row_top16_prologue(
                        tx,
                        row,
                        i32_tk_width,
                        pre,
                        nblk,
                        i32_init,
                        i32_local,
                        PINS,
                        smem.cand.ptr,
                        smem.sel.ptr,
                        smem.tmp.ptr,
                        arg_topk + fx.Int64(t) * i64_t_row * fx.Int64(4),
                        True,
                    )
                    reset_row(row, nb)
                    t = t + ktk
        else:
            if pid == i32_nwg - 1:
                collect_and_signal()
                wait_all()

    @flyc.jit
    def launch(
        arg_iq: fx.Int64,
        arg_kv: fx.Int64,
        arg_lut: fx.Int64,
        arg_d0: fx.Int64,
        arg_d1: fx.Int64,
        arg_d2: fx.Int64,
        arg_d3: fx.Int64,
        arg_bt: fx.Int64,
        arg_seq: fx.Int64,
        arg_cnt: fx.Int64,
        arg_f0: fx.Int64,
        arg_f1: fx.Int64,
        arg_f2: fx.Int64,
        arg_f3: fx.Int64,
        arg_q0: fx.Int64,
        arg_q1: fx.Int64,
        arg_q2: fx.Int64,
        arg_q3: fx.Int64,
        i32_rmax: fx.Int32,
        i64_page_stride: fx.Int64,
        i32_s: fx.Int32,
        i64_d_bytes: fx.Int64,
        i32_bt_stride: fx.Int32,
        i64_bt_bytes: fx.Int64,
        i32_num_reqs: fx.Int32,
        i32_me: fx.Int32,
        i32_nwg: fx.Int32,
        arg_topk: fx.Int64,
        i64_t_row: fx.Int64,
        i32_tk_width: fx.Int32,
        i32_scale: fx.Int32,
        i32_init: fx.Int32,
        i32_local: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            arg_iq,
            arg_kv,
            arg_lut,
            arg_d0,
            arg_d1,
            arg_d2,
            arg_d3,
            arg_bt,
            arg_seq,
            arg_cnt,
            arg_f0,
            arg_f1,
            arg_f2,
            arg_f3,
            arg_q0,
            arg_q1,
            arg_q2,
            arg_q3,
            i32_rmax,
            i64_page_stride,
            i32_s,
            i64_d_bytes,
            i32_bt_stride,
            i64_bt_bytes,
            i32_num_reqs,
            i32_me,
            i32_nwg,
            arg_topk,
            i64_t_row,
            i32_tk_width,
            i32_scale,
            i32_init,
            i32_local,
        ).launch(grid=(fx.Int64(i32_nwg), 1, 1), block=(64 * NW, 1, 1), stream=stream)

    launch.kernel_name = name
    return launch


assert CNT_SC < CNT_WORDS and SC_DONE + SC_MAX_WG <= FLAG_BYTES // 4
