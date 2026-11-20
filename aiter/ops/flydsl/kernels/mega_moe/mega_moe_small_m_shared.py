# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors
# ruff: noqa: B023
"""Replicated shared expert inside the small-input MegaMoE kernel (AITER_MEGA_SMALL_M_FUSE_SHARED).

The shared expert is a dense MLP on this rank's own rows (at most 32): no dispatch, no combine, local weights.

- Weights: MXFP4 in the AiterMxfp4OnlineLinearMethod layout (shuffle_weight layout (16, 16) and shuffle_scale,
  which equal the N-major layout of the routed W2), so the separate shared-expert GEMMs of larger batches read the
  same tensors. gate_up is [gate rows; up rows]: a unit loads gate block g and up block g and pairs their scales.
- Input: BF16 rows; consumers GEMM1_UNITS .. GEMM1_UNITS + 7 quantize them to MXFP8 (the routed producers' rule,
  one row per wave) into the runtime's buffer, and the GEMM1 units load their A rows after that (their first B
  steps are already in flight).
- GEMM1 (gate_up, a8w4): MXFP8 rows [rows, hidden] x [2 * inter, hidden]. Units are (n-tile of 64 gate and 64 up
  rows, K half): 2 * (2 * inter / 128) units, on the first consumer CTAs before they wait for the epoch gate.
  Each unit stores its FP32 partial tile; the second unit of a pair adds the two partials (FP32 addition is
  commutative, so the sum does not depend on which unit is second), applies the activation, quantizes to MXFP8
  (1x32 E8M0, the routed GEMM1 output rule) and stores [rows, inter] FP8 and row-major scales.
- GEMM2 (down, a8w4): [rows, inter] x MXFP4 [hidden, inter]. Units are (n-tile of 128 rows, K half), on the CTAs
  the combine does not take as reducers (the first to finish the routed GEMM2), while the reducers wait for the
  peers' rows; the second unit of a pair stores the sum as BF16 [rows, hidden].
- Cross-CTA handoffs (input rows, partials, GEMM1 output) are write-through (sc1) stores, then an agent-scope
  count without L2 maintenance; the last writer publishes the launch epoch. The counters return to 0 within
  every launch, so launches with and without the shared expert can interleave.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import arith, const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .. import communication_ops_utils as comm_ops
from ..act import situ_mul, tanh_via_sigmoid_f32
from .mega_moe_fused_gemm import (
    _PACK,
    AddrBuffer,
    AScaleLoader,
    AS2RLoader,
    ATileLoader,
    BScaleLoader,
    BWeightLoader,
    MfmaScaleGU,
    _buffer_load,
    _buffer_store,
    _make_buffer_from_addr,
    store_at,
    wait_lds_barrier,
)

SH_ROWS = 32
SH_TILE_N = 128
SH_K_STEP = 256
_SH_THREADS = 256
# Words of the int32 counter workspace (one 64-byte line apart where they are hot).
SH_CNT_G1 = 0  # GEMM1 pair arrivals, one word per n-tile
SH_CNT_G2 = 256  # GEMM2 pair arrivals
SH_CNT_DONE = 384  # finished GEMM1 n-tiles of this launch
SH_CNT_READY = 400  # epoch of the last launch whose GEMM1 output is complete
SH_CNT_IN_DONE = 416  # quantizing CTAs done with the input rows of this launch
SH_CNT_IN_READY = 432  # epoch of the last launch whose MXFP8 input rows are complete
SH_CNT_WORDS = 448
# CTAs that quantize the input rows (one row per wave).
SH_QUANT_CTAS = SH_ROWS // 4
# sc1 (agent scope): the partials, the MXFP8 input rows and the GEMM1 output are written by CTAs on other XCDs,
# which do not share L2. Those stores write through; the partials are also read through.
_CPOL_AGENT = 0x10
# A rows (input rows, GEMM1 output) are read through L2 after the flag that publishes them: this launch reads no
# line of them on any XCD before that flag, and a launch starts with L1 / L2 clean of the previous launch's lines
# (the assumption the routed GEMM2 handoff of a cut m-tile makes too). Then only the CU's L1 can be stale, and
# the readers drop it after the flag. Later steps hit L2.
A_LOAD_CM = 0
# Measurement stamps (shared_options(stamps=True)): i64 s_memrealtime words per CTA.
SH_STAMP_SLOTS = 16
SH_STAMP_CTAS = 1024


# Where GEMM1 gets its MXFP8 A rows: quantized while they go to LDS (default), by 8 CTAs into the runtime's buffer
# first, or (measurement only) written there by the caller.
SH_IN_INLINE, SH_IN_QUANT_CTAS, SH_IN_PREQUANT = 2, 0, 1


def shared_options(in_mode=SH_IN_QUANT_CTAS, la_g1=2, la_g2=2, g2_prefetch=False, stamps=False, skip=False,
                   tail_g2=True, tail_g1=False, after_plan=False):
    """Compile-time options of the fused shared expert, as the hashable tuple the kernel cache keys on.
    in_mode: SH_IN_*. stamps is measurement-only: the kernel records s_memrealtime stamps per CTA. la_g1 / la_g2: B steps in flight per GEMM1 / GEMM2 unit. g2_prefetch: GEMM2
    units pull their weight slice into L2 while they wait for GEMM1. skip (measurement only): no shared work at all
    (the routed timeline of a fused build). tail_g2: GEMM2 units run on the CTAs the combine does not take as
    reducers (the first to finish the routed GEMM2), while the reducers wait for the peers; otherwise on the last
    consumers right after GEMM1. tail_g1 (needs tail_g2 and inline input): GEMM1 units run there too, before
    the GEMM2 units, so nothing of the shared expert runs while the routed dispatch and plan are in flight.
    after_plan: the GEMM1 units (and the input quant) start once this rank's plan is published."""
    assert not tail_g1 or (tail_g2 and in_mode == SH_IN_INLINE)
    return (int(in_mode), int(la_g1), int(la_g2), bool(g2_prefetch), bool(stamps), bool(skip), bool(tail_g2),
            bool(tail_g1), bool(after_plan))


def _publish_epoch(addr_i64, epoch):
    """Release-store ``epoch`` at agent scope without L2 maintenance (no buffer_wbl2): every payload this flag
    covers was stored write-through (sc1) and completed (s_waitcnt) first."""
    op = llvm.AtomicRMWOp(llvm.AtomicBinOp.xchg, comm_ops._llvm_ptr_global(addr_i64), arith.unwrap(fx.Int32(epoch)),
                          llvm.AtomicOrdering.release, syncscope=fx.rocdl.SyncScope.Agent, alignment=4)
    op.operation.attributes["llvm.mmra"] = ir.Attribute.parse('#llvm.mmra_tag<"amdgcn-av":"none">')


@flyc.jit
def _count_and_publish(tid, cnt, done_word, total, ready_word, gate_epoch):
    """Thread 0, after this CTA's write-through stores completed: count the CTA; the last of ``total`` rewinds the
    count and publishes the epoch."""
    if tid == fx.Int32(0):
        done_addr = cnt + fx.Int64(done_word * 4)
        old = fx.Int32(comm_ops.atomic_add_agent_acq_rel_av_none(done_addr, fx.Int32(1)))
        if old == fx.Int32(total - 1):
            comm_ops.atomic_add_agent(done_addr, fx.Int32(-total))
            _publish_epoch(cnt + fx.Int64(ready_word * 4), gate_epoch)


def _now():
    return fx.Int64(llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], []))


@flyc.jit
def stamp(tid, base, cta, slot):
    """Thread 0: record s_memrealtime in word `slot` of CTA `cta` (measurement builds only)."""
    if tid == fx.Int32(0):
        store_at(_now(), AddrBuffer(base), cta * fx.Int32(SH_STAMP_SLOTS) + fx.Int32(slot))


def shared_units(hidden, inter):
    """(GEMM1 units, GEMM2 units) of the fused shared expert."""
    return 2 * (2 * inter // SH_TILE_N), 2 * (hidden // SH_TILE_N)


def shared_part_bytes(hidden, inter):
    g1, g2 = shared_units(hidden, inter)
    return (g1 + g2) * 4 * _SH_THREADS * 16


class _AddrATileLoader(ATileLoader):
    """A rows read from a raw address (row 0 at x_addr) with an optional load cache policy."""

    def __init__(self, *, x_addr, load_cm=0, **kwargs):
        super().__init__(x_tensor=x_addr, **kwargs)
        self._x_addr = x_addr
        self._load_cm = int(load_cm)

    def for_tile(self, tile_row_base_i32, valid_rows_i32=None, m_tile=None):
        assert valid_rows_i32 is not None
        nrec = fx.Int32(valid_rows_i32) * fx.Int32(self._row_bytes)
        base = fx.Int64(self._x_addr) + fx.Int64(tile_row_base_i32) * fx.Int64(self._row_bytes)
        self._tile_rsrc = _make_buffer_from_addr(base, fx.Int32, 4, num_records_bytes=nrec)
        chunks_per_row = self._k_step_bytes // 16
        row_stride_i32 = self._k_step_bytes // 4
        total_chunks = self._sort_block_m * chunks_per_row
        self._chunks = []
        for c in range_constexpr(0, total_chunks, self._total_threads):
            lin = fx.Int32(c) + fx.Int32(self._tx)
            row = lin // fx.Int32(chunks_per_row)
            chunk = lin % fx.Int32(chunks_per_row)
            col_i32 = chunk * fx.Int32(4)
            swz = row * fx.Int32(row_stride_i32) + (col_i32 ^ ((row & fx.Int32(15)) << fx.Int32(2)))
            self._chunks.append((swz * fx.Int32(4), row * fx.Int32(self._row_bytes) + chunk * fx.Int32(16)))

    def load_regs(self, k_step_byte_off):
        koff = fx.Int32(k_step_byte_off)
        return [
            (lds_byte, _buffer_load(self._tile_rsrc, (chunk_base + koff) // fx.Int32(16), fx.Int32, 4, self._load_cm))
            for lds_byte, chunk_base in self._chunks
        ]


class _AddrAScaleLoader(AScaleLoader):
    """A scales ([rows, K/32] u8, row-major) staged from a raw buffer with an optional load cache policy."""

    def __init__(self, *, load_cm=0, **kwargs):
        super().__init__(**kwargs)
        self._load_cm = int(load_cm)

    def stage(self, lds_ascale, tile_row_base_i32):
        total = self._sort_block_m * self._n_scale
        assert total % 16 == 0
        base = tile_row_base_i32 * fx.Int32(self._n_scale)
        n16 = total // 16
        cm = self._load_cm

        @flyc.jit
        def copy_chunk(lin: fx.Int32):
            if lin < fx.Int32(n16):
                v = _buffer_load(self._rsrc, (base + lin * fx.Int32(16)) // fx.Int32(16), fx.Int32, 4, cm)
                dst = fx.make_view(
                    fx.add_offset(fx.recast_iter(fx.Int32, lds_ascale.ptr), lin * fx.Int32(4)),
                    fx.make_layout(4, 1),
                )
                fragment = fx.make_rmem_tensor(4, fx.Int32)
                fragment.store(v)
                fx.copy(fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32), fragment, dst)

        for c in range_constexpr(0, n16, self._total_threads):
            copy_chunk(fx.Int32(c) + fx.Int32(self._tx))


class _Fp8ASource:
    """A from MXFP8 rows another phase of this launch wrote ([rows, K] FP8, [rows, K/32] E8M0 row-major)."""

    def __init__(self, a_gather, a_scale):
        self._g = a_gather
        self._s = a_scale

    def begin(self, rows):
        self._g.for_tile(fx.Int32(0), rows)
        self._lds_bytes = [lb for lb, _c in self._g._chunks]

    def regs(self, k_abs):
        return [v for _lb, v in self._g.load_regs(k_abs * fx.Int32(SH_K_STEP))]

    def put(self, a_buf, regs, base_i32, k_abs, a_scale_lds):
        self._g.store(a_buf, list(zip(self._lds_bytes, regs)), base_i32)

    def stage(self, a_scale_lds):
        self._s.stage(a_scale_lds, fx.Int32(0))


class _Bf16QuantASource:
    """A from BF16 rows [rows, row_elems], quantized to MXFP8 while it goes to LDS (the routed producers' rule,
    _quantize_row_mxfp8: scale 2^ceil(log2(amax / 448)) per 32 columns). Thread t owns 32-column group t % 8 of
    row t / 8 in every 256-column step: four 16-byte loads, one scale byte, two swizzled 16-byte LDS writes."""

    def __init__(self, *, x_addr, row_elems, n_scale):
        tid = fx.Int32(fx.thread_idx.x)
        self._row = tid >> fx.Int32(3)
        self._grp = tid & fx.Int32(7)
        self._x_addr = x_addr
        self._row_bytes = 2 * row_elems
        self._n_scale = n_scale
        assert SH_ROWS * 8 == _SH_THREADS

    def begin(self, rows):
        self._rsrc = _make_buffer_from_addr(self._x_addr, fx.Int32, 4,
                                            num_records_bytes=rows * fx.Int32(self._row_bytes))

    def regs(self, k_abs):
        base = self._row * fx.Int32(self._row_bytes // 16) + (k_abs * fx.Int32(SH_K_STEP) + self._grp * fx.Int32(32)) \
            // fx.Int32(8)
        return [_buffer_load(self._rsrc, base + fx.Int32(i), fx.Int32, 4) for i in range(4)]

    def put(self, a_buf, regs, base_i32, k_abs, a_scale_lds):
        inv_max_pos = fx.Int32(0x3B124925).bitcast(fx.Float32)  # 1/448, fp8 e4m3 max
        vals = []
        for r in regs:
            v = fx.Vector(r).bitcast(fx.BFloat16).to(fx.Float32)
            vals += [v[e] for e in range(8)]
        m = fx.Float32(1e-10)
        for v in vals:
            m = m.maximumf(v.maximumf(fx.Float32(0.0) - v))
        working = (m * inv_max_pos).bitcast(fx.Int32)
        mantissa = working & fx.Int32(0x7FFFFF)
        biased_exp = (working >> fx.Int32(23)) & fx.Int32(0xFF)
        e8m0 = (mantissa != fx.Int32(0)).select(biased_exp + fx.Int32(1), biased_exp)
        e8m0 = (e8m0 > fx.Int32(255)).select(fx.Int32(255), e8m0)
        qs = ((fx.Int32(254) - e8m0) << fx.Int32(23)).bitcast(fx.Float32)
        words = []
        for w in range(8):
            pk = rocdl.cvt_pk_fp8_f32(T.i32, vals[4 * w] * qs, vals[4 * w + 1] * qs, fx.Int32(0), 0)
            pk = rocdl.cvt_pk_fp8_f32(T.i32, vals[4 * w + 2] * qs, vals[4 * w + 3] * qs, pk, 1)
            words.append(pk)
        row = self._row
        lds_i32 = fx.recast_iter(fx.Int32, a_buf.ptr)
        for h in range(2):
            chunk = self._grp * fx.Int32(2) + fx.Int32(h)
            off = fx.Int32(base_i32) + row * fx.Int32(SH_K_STEP // 4) + ((chunk ^ (row & fx.Int32(15))) << fx.Int32(2))
            dst = fx.make_view(fx.add_offset(lds_i32, off), fx.make_layout(4, 1))
            fragment = fx.make_rmem_tensor(4, fx.Int32)
            fragment.store(Vec.from_elements(words[4 * h:4 * h + 4], fx.Int32))
            fx.copy(fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32), fragment, dst)
        s_off = row * fx.Int32(self._n_scale) + k_abs * fx.Int32(SH_K_STEP // 32) + self._grp
        fx.ptr_store(Vec.from_elements([e8m0.to(fx.Int8)], fx.Int8),
                     fx.add_offset(fx.recast_iter(fx.Int8, a_scale_lds.ptr), fx.make_int_tuple(s_off)))

    def stage(self, a_scale_lds):
        pass


# fmt: off
@flyc.jit
def _sh_k_loop(n_row, k0, rows, asrc, a_s2r, b_loader, b_scale, a_scale, mfma, a_buf, a_scale_lds, K_ITERS, LA,
    wait_hook, DA=None):
# fmt: on
    """K steps [k0, k0 + K_ITERS) of one 32 x 128 a8w4 tile with B and A both issued LA steps ahead.

    As do_tile_la (same MFMA order per accumulator), plus an A register queue: A is written by other CTAs of this
    launch, so it misses in L2 on its first touch and a one-step prefetch would expose that latency every step.
    The first LA B steps are issued before ``wait_hook`` (if any) runs; A is loaded after it.
    DA (default LA, at most LA): A steps in flight. Returns the accumulators (index mi * 2 + ni).
    """
    DA = LA if DA is None else DA
    assert 1 <= DA <= LA
    N_ACC = 4
    NUM_ACC_N = 2
    NUM_B = NUM_ACC_N * _PACK
    NUM_SB = NUM_ACC_N // _PACK
    sb_cm = 3
    a_lds_i32 = SH_ROWS * SH_K_STEP // 4
    last = K_ITERS - 1
    init = [mfma.zero_value for _ in range(N_ACC)]
    for q in range_constexpr(LA):
        init += [h for ni_list in b_loader.load_step(n_row, k0 + fx.Int32(q)) for h in ni_list]
    for q in range_constexpr(LA):
        init += b_scale.load_step(n_row, k0 + fx.Int32(q), sb_cm)
    if const_expr(wait_hook is not None):
        wait_hook()
    asrc.begin(rows)
    # A of local step min(k, last): the queue tail past the last step reloads it (never used).
    a0 = asrc.regs(k0)
    n_a = len(a0)
    asrc.stage(a_scale_lds)
    asrc.put(a_buf, a0, fx.Int32(0), k0, a_scale_lds)
    for q in range_constexpr(DA):
        init += asrc.regs(k0 + fx.Int32(min(1 + q, last)))
    wait_lds_barrier(63)
    B_END = N_ACC + LA * NUM_B
    SB_END = B_END + LA * NUM_SB

    def unpack(state):
        acc = [Vec(a) for a in state[:N_ACC]]
        bq = []
        for q in range_constexpr(LA):
            base = N_ACC + q * NUM_B
            bq.append([[Vec(state[base + ni * _PACK + ks]) for ks in range(_PACK)] for ni in range(NUM_ACC_N)])
        sbq = [[fx.Int32(state[B_END + q * NUM_SB + g]) for g in range(NUM_SB)] for q in range(LA)]
        aq = [[Vec(state[SB_END + q * n_a + c]) for c in range(n_a)] for q in range(DA)]
        return acc, bq, sbq, aq

    def pack(acc, bq, sbq, aq):
        out = list(acc)
        for b in bq:
            out += [h for ni_list in b for h in ni_list]
        for sb in sbq:
            out += list(sb)
        for a in aq:
            out += list(a)
        return out

    def step(sp, acc, bq, sbq, aq, issue, a_next, a_issue):
        cur_off = (sp & fx.Int32(1)) * fx.Int32(a_lds_i32)
        nxt_off = ((sp + fx.Int32(1)) & fx.Int32(1)) * fx.Int32(a_lds_i32)
        kg = k0 + sp
        kl = kg + fx.Int32(LA)
        sb_new = b_scale.load_step(n_row, kl, sb_cm) if issue else None
        sa = a_scale.load_step(a_scale_lds, kg)
        a_new = None
        if const_expr(a_issue):
            # A of local step sp + 1 + DA, clamped to the last step.
            nk = sp + fx.Int32(1 + DA)
            a_new = asrc.regs(k0 + (nk < fx.Int32(last)).select(nk, fx.Int32(last)))

        def a_load(mi, ks, _base=cur_off):
            return a_s2r.load_operand(a_buf, mi, ks, _base)

        def load_next(ni, _kn=kl):
            return b_loader.load_ni(n_row, ni, _kn)

        if const_expr(issue):
            acc, b_new = mfma.call_pipe(a_load, bq[0], acc, sa, sbq[0], load_next)
            bq = bq[1:] + [b_new]
            sbq = sbq[1:] + [sb_new]
        else:
            acc = mfma.call(a_load, bq[0], acc, sa, sbq[0])
            bq = bq[1:]
            sbq = sbq[1:]
        if const_expr(a_next):
            asrc.put(a_buf, aq[0], nxt_off, kg + fx.Int32(1), a_scale_lds)
            wait_lds_barrier()
        aq = aq[1:] + ([a_new] if a_issue else [])
        return acc, bq, sbq, aq

    n_loop = (K_ITERS - LA) // LA
    for it_i, state in range(0, n_loop, 1, init=init):
        sp0 = fx.Int32(it_i) * fx.Int32(LA)
        acc, bq, sbq, aq = unpack(state)
        for u in range_constexpr(LA):
            acc, bq, sbq, aq = step(sp0 + fx.Int32(u), acc, bq, sbq, aq, True, True, True)
        state = yield pack(acc, bq, sbq, aq)
    acc, bq, sbq, aq = unpack(state)
    for k in range_constexpr(n_loop * LA, K_ITERS):
        acc, bq, sbq, aq = step(fx.Int32(k), acc, bq, sbq, aq, k + LA <= K_ITERS - 1, k < K_ITERS - 1,
                                k + 1 + DA <= K_ITERS - 1)
    # The epilogue reuses the A buffer.
    wait_lds_barrier()
    return acc


def _act_mul(gate, up, act, situ_beta, situ_linear_beta):
    if const_expr(act == "situv2"):
        b = fx.Float32(situ_beta)
        br = fx.Float32(1.0 / situ_beta)
        lb = fx.Float32(situ_linear_beta)
        lbr = fx.Float32(1.0 / situ_linear_beta)
        return situ_mul(gate, up, b, br, lb, lbr, tanh=tanh_via_sigmoid_f32)
    emu = (gate * fx.Float32(-1.4426950408889634)).exp2()
    return gate * (fx.Float32(1.0) / (fx.Float32(1.0) + emu)) * up


def _lds_f32_store(c_ptr, idx, value):
    fx.ptr_store(Vec.from_elements([value], fx.Float32), fx.add_offset(c_ptr, fx.make_int_tuple(idx)))


def _lds_f32_load4(c_ptr, idx):
    return fx.make_view(fx.add_offset(c_ptr, fx.make_int_tuple(idx)), fx.make_layout(4, 1)).load()


def _pair_partner_sum(acc, tid, slot, part_addr):
    """acc + the partial the other unit of the pair stored (FP32, commutative)."""
    part_rsrc = _make_buffer_from_addr(part_addr, fx.Int32, 4)
    partner = slot ^ fx.Int32(1)
    out = []
    for i in range_constexpr(4):
        raw = _buffer_load(part_rsrc, (partner * fx.Int32(4) + fx.Int32(i)) * fx.Int32(_SH_THREADS) + tid, fx.Int32, 4,
                           _CPOL_AGENT)
        out.append(Vec(acc[i]) + Vec(raw).bitcast(fx.Float32))
    return out


# fmt: off
@flyc.jit
def _sh_arrive(acc, tid, slot, part_addr, pair_addr, flag_ptr):
# fmt: on
    """Store this unit's partial and count it on its pair; returns 1 on the pair's second unit (CTA-uniform)."""
    for i in range_constexpr(4):
        comm_ops.av_store_b128(
            part_addr + fx.Int64((slot * fx.Int32(4) + fx.Int32(i)) * fx.Int32(_SH_THREADS) + tid) * fx.Int64(16),
            Vec(acc[i]))
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.barrier()
    if tid == fx.Int32(0):
        arrival = fx.Int32(comm_ops.atomic_add_agent_acq_rel_av_none(pair_addr, fx.Int32(1)))
        if arrival == fx.Int32(1):
            # Both units arrived: rewind for the next launch.
            comm_ops.atomic_add_agent(pair_addr, fx.Int32(-2))
        fx.ptr_store(arrival, flag_ptr)
    fx.barrier()
    return fx.Int32(rocdl.readfirstlane(T.i32, fx.ptr_load(flag_ptr).ir_value()))


# fmt: off
@flyc.jit
def _sh_g1_finish(acc, tid, wave, n_tile, slot, rows, gate_epoch, c_ptr, a, inter, g1_tiles, act, situ_beta,
    situ_linear_beta):
# fmt: on
    """Second GEMM1 unit of a pair: sum, activation, MXFP8 quant, store; the last n-tile publishes the epoch."""
    tot = _pair_partner_sum(acc, tid, slot, a["part"])
    lane = tid % fx.Int32(64)
    l16 = lane % fx.Int32(16)
    ld4 = (lane // fx.Int32(16)) * fx.Int32(4)
    out_cols = SH_TILE_N // 2
    # Gate (ni 0) and up (ni 1) of 16 output columns per wave, rows mi * 16 + ld4 + ii.
    for mi in range_constexpr(2):
        g = Vec(tot[mi * 2])
        u = Vec(tot[mi * 2 + 1])
        col = wave * fx.Int32(16) + l16
        for ii in range_constexpr(4):
            row = fx.Int32(mi * 16) + ld4 + fx.Int32(ii)
            _lds_f32_store(c_ptr, row * fx.Int32(out_cols) + col,
                           _act_mul(g[ii], u[ii], act, situ_beta, situ_linear_beta))
    fx.barrier()
    # Thread t quantizes 16 columns (t % 4) of row t / 4; rows past `rows` (incl. t >= 128) are out of bounds.
    row = tid >> fx.Int32(2)
    chunk = tid & fx.Int32(3)
    vals = []
    for q in range_constexpr(4):
        frag = _lds_f32_load4(c_ptr, (row & fx.Int32(31)) * fx.Int32(out_cols) + chunk * fx.Int32(16) + fx.Int32(4 * q))
        vals += [frag[e] for e in range(4)]
    m = fx.Float32(0.0)
    for v in vals:
        m = m.maximumf(v.maximumf(fx.Float32(0.0) - v))
    m = m.maximumf(m.shuffle_xor(fx.Int32(1), fx.Int32(64)))
    # Routed GEMM1 output rule (SiluQuantEpilogue): round the max to a power of two, 2^8 below it.
    max_rounded = (m.bitcast(fx.Int32) + fx.Int32(0x400000)) & fx.Int32(0xFF800000)
    e = (max_rounded >> fx.Int32(23)) - fx.Int32(8)
    e8m0 = (e > fx.Int32(0)).select(e, fx.Int32(0))
    qscale = ((fx.Int32(254) - e8m0) << fx.Int32(23)).bitcast(fx.Float32)
    words = []
    for w in range_constexpr(4):
        p = rocdl.cvt_pk_fp8_f32(T.i32, vals[4 * w] * qscale, vals[4 * w + 1] * qscale, fx.Int32(0), 0)
        p = rocdl.cvt_pk_fp8_f32(T.i32, vals[4 * w + 2] * qscale, vals[4 * w + 3] * qscale, p, 1)
        words.append(p)
    gcol = n_tile * fx.Int32(out_cols) + chunk * fx.Int32(16)
    mid_rsrc = _make_buffer_from_addr(a["mid"], fx.Int32, 4, num_records_bytes=rows * fx.Int32(inter))
    _buffer_store(mid_rsrc, (row * fx.Int32(inter) + gcol) // fx.Int32(16), Vec.from_elements(words, fx.Int32),
                  fx.Int32, 4, _CPOL_AGENT)
    n_scale = inter // 32
    ms_rsrc = _make_buffer_from_addr(a["mid_scale"], fx.Int8, num_records_bytes=rows * fx.Int32(n_scale))
    s_off = row * fx.Int32(n_scale) + (gcol >> fx.Int32(5))
    s_off = ((chunk & fx.Int32(1)) == fx.Int32(0)).select(s_off, fx.Int32(0x40000000))
    _buffer_store(ms_rsrc, s_off, e8m0.to(fx.Int8), fx.Int8, 1, _CPOL_AGENT)
    # Publish: the write-through stores of this CTA complete, then the count (no L2 writeback needed).
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.barrier()
    _count_and_publish(tid, a["cnt"], SH_CNT_DONE, g1_tiles, SH_CNT_READY, gate_epoch)
    fx.barrier()


# fmt: off
@flyc.jit
def _sh_g2_finish(acc, tid, wave, n_tile, slot, rows, c_ptr, a, hidden):
# fmt: on
    """Second GEMM2 unit of a pair: sum and store [rows, 128] BF16 of the shared output."""
    tot = _pair_partner_sum(acc, tid, slot, a["part"])
    lane = tid % fx.Int32(64)
    l16 = lane % fx.Int32(16)
    ld4 = (lane // fx.Int32(16)) * fx.Int32(4)
    for mi in range_constexpr(2):
        for ni in range_constexpr(2):
            v = Vec(tot[mi * 2 + ni])
            col = wave * fx.Int32(32) + fx.Int32(ni * 16) + l16
            for ii in range_constexpr(4):
                row = fx.Int32(mi * 16) + ld4 + fx.Int32(ii)
                _lds_f32_store(c_ptr, row * fx.Int32(SH_TILE_N) + col, v[ii])
    fx.barrier()
    # Thread t stores 16 columns (t % 8) of row t / 8 as two 16-byte stores.
    row = tid >> fx.Int32(3)
    chunk = tid & fx.Int32(7)
    vals = []
    for q in range_constexpr(4):
        frag = _lds_f32_load4(c_ptr, row * fx.Int32(SH_TILE_N) + chunk * fx.Int32(16) + fx.Int32(4 * q))
        vals += [frag[e] for e in range(4)]
    packed = Vec.from_elements(vals, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)
    out_rsrc = _make_buffer_from_addr(a["out"], fx.Int32, 4, num_records_bytes=rows * fx.Int32(hidden * 2))
    base16 = (row * fx.Int32(hidden) + n_tile * fx.Int32(SH_TILE_N) + chunk * fx.Int32(16)) // fx.Int32(8)
    for h in range_constexpr(2):
        _buffer_store(out_rsrc, base16 + fx.Int32(h), Vec.from_elements([packed[4 * h + j] for j in range(4)], fx.Int32),
                      fx.Int32, 4)
    wait_lds_barrier()


# fmt: off
@flyc.jit
def _sh_quant_rows(q, tid, rows, gate_epoch, x_addr, a, hidden, quantize_row):
# fmt: on
    """Quantizing CTA q: BF16 row 4q + wave -> MXFP8 row and row-major scales; the last CTA publishes the epoch."""
    wave = fx.Int32(rocdl.readfirstlane(T.i32, tid // fx.Int32(64)))
    lane = tid % fx.Int32(64)
    row = q * fx.Int32(4) + wave
    if row < rows:
        values, scale = quantize_row(AddrBuffer(x_addr + fx.Int64(row) * fx.Int64(2 * hidden)), lane, hidden // 4,
                                     hidden // 128)
        inp = _make_buffer_from_addr(a["inp"] + fx.Int64(row) * fx.Int64(hidden), fx.Int32, 4)
        for ci in range_constexpr(len(values)):
            # Chunk ci of lane l is fp8 elements [ci * 1024 + l * 16, +16).
            _buffer_store(inp, fx.Int32(ci * 64) + lane, values[ci], fx.Int32, 4, _CPOL_AGENT)
        if lane < fx.Int32(hidden // 128):
            sc = _make_buffer_from_addr(a["inp_scale"] + fx.Int64(row) * fx.Int64(hidden // 32), fx.Int32)
            _buffer_store(sc, lane, scale, fx.Int32, 1, _CPOL_AGENT)
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0, expcnt=0)
    fx.barrier()
    _count_and_publish(tid, a["cnt"], SH_CNT_IN_DONE, SH_QUANT_CTAS, SH_CNT_IN_READY, gate_epoch)
    fx.barrier()


@flyc.jit
def _sh_wait_ready(tid, ready_addr, gate_epoch):
    """Wait until another phase of this launch published its output (GEMM2: GEMM1's; GEMM1: the input rows)."""
    if tid == fx.Int32(0):
        comm_ops.wait_i32_until_equals(ready_addr, gate_epoch)
    fx.barrier()
    comm_ops.invalidate_l1()


class _GUSplitBWeightLoader(BWeightLoader):
    """gate_up B of [gate rows; up rows]: ni 0 reads gate block g, ni 1 up block g (g = row_base / 32), the pair
    the routed W1 interleaves in 16-row blocks."""

    def __init__(self, *, up_blocks, **kwargs):
        super().__init__(**kwargs)
        assert self._num_acc_n == 2
        self._up_blocks = int(up_blocks)

    def _load_pack(self, row_base_i32, ni, kstep_i32, ksub):
        lane_row = fx.Int32(self._lane % 16)
        lane_k = fx.Int32(self._lane // 16)
        n_blk = row_base_i32 // fx.Int32(32) + fx.Int32(ni * self._up_blocks)
        k0 = kstep_i32 * fx.Int32(2) + fx.Int32(ksub)
        byte = (n_blk * fx.Int32(self._stride_n0) + k0 * fx.Int32(self._stride_k0)
                + lane_k * fx.Int32(self._stride_klane) + lane_row * fx.Int32(self._stride_nlane))
        return _buffer_load(self._w_rsrc, byte // fx.Int32(16), fx.Int32, 4, self._cache_modifier)


class _GUSplitBScaleLoader(BScaleLoader):
    """Scales of _GUSplitBWeightLoader's two blocks in one word, as the MFMA pairs them (opsel n-pack 0 = gate,
    1 = up). A scale word of the shuffle_scale layout holds bytes (k-pack 0, n-pack 0), (0, 1), (1, 0), (1, 1) of
    two consecutive 16-row blocks; gate block g is n-pack g % 2 of 32-row group g / 2, up block g of group
    (inter / 16 + g) / 2."""

    def __init__(self, *, up_blocks, **kwargs):
        super().__init__(**kwargs)
        assert self._n_groups == 1 and up_blocks % 2 == 0
        self._up_groups = int(up_blocks) // 2

    def load_step(self, base_row_i32, kstep_i32, cache_modifier=0):
        g = base_row_i32 // fx.Int32(32)
        shift = (g & fx.Int32(1)) * fx.Int32(8)
        kterm = kstep_i32 * fx.Int32(64)
        lane = fx.Int32(self._lane_off)
        words = [
            _buffer_load(self._rsrc, (grp * fx.Int32(self._row_stride)) + kterm + lane, fx.Int32,
                         cache_modifier=cache_modifier) >> shift
            for grp in (g >> fx.Int32(1), (g >> fx.Int32(1)) + fx.Int32(self._up_groups))
        ]
        gw, uw = words
        mask = fx.Int32(0xFF)
        return [(gw & mask) | ((uw & mask) << fx.Int32(8)) | (((gw >> fx.Int32(16)) & mask) << fx.Int32(16))
                | (((uw >> fx.Int32(16)) & mask) << fx.Int32(24))]


def _sh_hook_then_stamp(hook, st, slot):
    if hook is not None:
        hook()
    st(slot)


# fmt: off
@flyc.jit
def _sh_prefetch_then_wait(tid, w_addr, n_tile, kh, K, rows_in, cnt, wait):
# fmt: on
    sink = _sh_prefetch_l2(tid, w_addr, n_tile, kh, K, rows_in, None)
    wait()
    # Keep the prefetch loads: a store no launch takes (rows_in is at most the runtime's MTPR).
    if (sink == fx.Int32(0x13579BDF)) & (rows_in > fx.Int32(0x40000000)):
        store_at(sink, AddrBuffer(cnt), fx.Int32(SH_CNT_WORDS - 1))


def _loaders(*, K, w_addr, s_addr, x_addr, xs_addr, load_cm, gu_up_blocks=0, b_cm=3, bf16_x=False):
    """bf16_x: x_addr holds BF16 rows [rows, K] that the A source quantizes itself (xs_addr unused)."""
    a_s2r = AS2RLoader(k_step_bytes=SH_K_STEP, swizzle=True)
    # Weights are read once per launch: stream them.
    w_rsrc = _make_buffer_from_addr(w_addr, fx.Int32, 4)
    s_rsrc = _make_buffer_from_addr(s_addr, fx.Int32)
    if gu_up_blocks:
        b_loader = _GUSplitBWeightLoader(up_blocks=gu_up_blocks, w_rsrc=w_rsrc, num_acc_n=2, model_dim=K,
                                         cache_modifier=3)
        b_scale = _GUSplitBScaleLoader(up_blocks=gu_up_blocks, scale_rsrc=s_rsrc, num_acc_n=2, model_dim=K)
    else:
        b_loader = BWeightLoader(w_rsrc=w_rsrc, num_acc_n=2, model_dim=K, cache_modifier=b_cm)
        b_scale = BScaleLoader(scale_rsrc=s_rsrc, num_acc_n=2, model_dim=K)
    a_scale = _AddrAScaleLoader(load_cm=load_cm, scale_rsrc=_make_buffer_from_addr(xs_addr, fx.Int32, 4), m_repeat=2,
                                model_dim=K, sort_block_m=SH_ROWS, total_threads=_SH_THREADS)
    if bf16_x:
        asrc = _Bf16QuantASource(x_addr=x_addr, row_elems=K, n_scale=K // 32)
    else:
        asrc = _Fp8ASource(_AddrATileLoader(x_addr=x_addr, load_cm=load_cm, row_bytes=K, sort_block_m=SH_ROWS,
                                            k_step_bytes=SH_K_STEP, total_threads=_SH_THREADS, swizzle=True), a_scale)
    mfma = MfmaScaleGU(m_repeat=2, num_acc_n=2)
    return asrc, a_s2r, b_loader, b_scale, a_scale, mfma


# fmt: off
@flyc.jit
def _sh_prefetch_l2(tid, w_addr, n_tile, kh, K, rows_in, sink):
# fmt: on
    """Pull this GEMM2 unit's weight slice (8 blocks of 16 rows x one K half) into L2; returns a value that
    depends on every load (the caller keeps it alive), so they stay in flight while the caller waits."""
    rsrc = _make_buffer_from_addr(w_addr, fx.Int32, 4)
    half_bytes = K // 2 // 2  # FP4 bytes of one row's K half
    blk_bytes = 16 * (K // 2)
    chunks = 8 * 16 * half_bytes // 16
    x = fx.Int32(0)
    for i in range_constexpr(chunks // _SH_THREADS):
        lin = fx.Int32(i * _SH_THREADS) + tid
        blk = lin // fx.Int32(16 * half_bytes // 16)
        within = lin - blk * fx.Int32(16 * half_bytes // 16)
        byte = (n_tile * fx.Int32(8) + blk) * fx.Int32(blk_bytes) + kh * fx.Int32(16 * half_bytes) + within * fx.Int32(16)
        x = x ^ Vec(_buffer_load(rsrc, byte // fx.Int32(16), fx.Int32, 4))[0]
    return x


def make_shared_expert(*, hidden, inter, consumers, act, situ_beta, situ_linear_beta, quantize_row, options=None,
                       tail_ctas=0):
    """The fused shared-expert phases (see the module docstring): (pre, tail). pre(...) runs on a consumer CTA
    before the gate; tail(...) on a CTA whose combine ticket is below tail_ctas (the CTAs the combine does not
    take as reducers), None unless options say tail_g2. quantize_row: the routed producers' BF16 -> MXFP8 row
    quant (mega_moe_small_m._quantize_row_mxfp8). options: shared_options()."""
    in_mode, la_g1, la_g2, g2_prefetch, stamps, skip, tail_g2, tail_g1, after_plan = (
        options if options is not None else shared_options())
    assert act in ("silu", "situv2")
    assert hidden % (2 * SH_K_STEP) == 0 and inter % (2 * SH_K_STEP) == 0, "K halves must be whole 256-wide steps"
    assert (2 * inter) % SH_TILE_N == 0 and hidden % SH_TILE_N == 0
    g1_units, g2_units = shared_units(hidden, inter)
    g1_tiles = g1_units // 2
    assert g1_tiles <= SH_CNT_G2 - SH_CNT_G1 and g2_units // 2 <= SH_CNT_DONE - SH_CNT_G2
    # One unit per CTA: GEMM1 on the first consumers, GEMM2 on the last (or on the first combine non-reducers);
    # the input quant right after GEMM1.
    assert consumers >= g1_units + SH_QUANT_CTAS and consumers >= g2_units, (consumers, g1_units, g2_units)
    assert not tail_g2 or tail_ctas >= g2_units, (tail_ctas, g2_units)
    assert not tail_g1 or tail_ctas >= g1_units, (tail_ctas, g1_units)
    assert hidden % 1024 == 0 and hidden // 128 <= 64, "whole 1 KiB chunks per row, one scale word per lane"
    g1_k_iters = hidden // SH_K_STEP // 2
    g2_k_iters = inter // SH_K_STEP // 2
    assert g1_k_iters >= la_g1 and g2_k_iters >= la_g2

    # fmt: off
    @flyc.jit
    def shared_expert(tid, consumer, rows_in, gate_epoch, a_buf, a_scale_lds, flag_ptr, a, x_addr, cta):
    # fmt: on
        """a: dict of i64 addresses (gu_w, gu_s, dn_w, dn_s, inp, inp_scale, mid, mid_scale, part, cnt, out,
        stamps); x_addr: the BF16 input rows [rows_in, hidden]; cta: this CTA's stamp row."""

        def st(slot):
            if const_expr(stamps):
                stamp(tid, a["stamps"], cta, slot)

        rows = (rows_in < fx.Int32(SH_ROWS)).select(rows_in, fx.Int32(SH_ROWS))
        wave = fx.Int32(rocdl.readfirstlane(T.i32, tid // fx.Int32(64)))
        c_ptr = fx.recast_iter(fx.Float32, a_buf.ptr)
        # The LDS pool still holds the entry ticket some threads may not have read yet.
        fx.barrier()
        if const_expr(skip):
            rows = fx.Int32(0)
        if const_expr(after_plan):
            # The plan word's high half is the epoch of the launch that published it.
            if rows > fx.Int32(0):
                if tid == fx.Int32(0):
                    comm_ops.spin_until_shifted_eq_i64(a["plan"], gate_epoch, shift=32)
                fx.barrier()
        if rows > fx.Int32(0):
            wait_in = None
            if const_expr(in_mode == SH_IN_QUANT_CTAS):
                q = consumer - fx.Int32(g1_units)
                if (q >= fx.Int32(0)) & (q < fx.Int32(SH_QUANT_CTAS)):
                    _sh_quant_rows(q, tid, rows, gate_epoch, x_addr, a, hidden, quantize_row)
                    st(8)
                wait_in = functools.partial(_sh_wait_ready, tid, a["cnt"] + fx.Int64(SH_CNT_IN_READY * 4), gate_epoch)
            if const_expr(not tail_g1):
                if consumer < fx.Int32(g1_units):
                    g1_unit(consumer, tid, wave, rows, gate_epoch, a_buf, a_scale_lds, flag_ptr, a, c_ptr, x_addr, cta,
                            wait_in)
            if const_expr(not tail_g2):
                u2 = consumer - fx.Int32(consumers - g2_units)
                if u2 >= fx.Int32(0):
                    g2_unit(u2, tid, wave, rows, rows_in, gate_epoch, a_buf, a_scale_lds, flag_ptr, a, c_ptr, cta)
        st(9)

    # fmt: off
    @flyc.jit
    def g1_unit(u, tid, wave, rows, gate_epoch, a_buf, a_scale_lds, flag_ptr, a, c_ptr, x_addr, cta, wait_in):
    # fmt: on
        def st(slot):
            if const_expr(stamps):
                stamp(tid, a["stamps"], cta, slot)

        n_tile = u >> fx.Int32(1)
        kh = u & fx.Int32(1)
        inline = in_mode == SH_IN_INLINE
        ld = _loaders(K=hidden, w_addr=a["gu_w"], s_addr=a["gu_s"], x_addr=x_addr if inline else a["inp"],
                      xs_addr=a["inp_scale"], load_cm=A_LOAD_CM, gu_up_blocks=inter // 16, bf16_x=inline)
        hook1 = wait_in
        if const_expr(stamps):
            hook1 = functools.partial(_sh_hook_then_stamp, wait_in, st, 1)
        # BF16 A rows take twice the registers of MXFP8 ones: one step ahead (they come from L2).
        acc = _sh_k_loop(n_tile * fx.Int32(SH_TILE_N) + wave * fx.Int32(SH_TILE_N // 4),
                         kh * fx.Int32(g1_k_iters), rows, *ld, a_buf, a_scale_lds, g1_k_iters, la_g1, hook1,
                         1 if inline else None)
        st(2)
        second = _sh_arrive(acc, tid, u, a["part"], a["cnt"] + fx.Int64(n_tile * fx.Int32(4)), flag_ptr)
        st(3)
        if second == fx.Int32(1):
            _sh_g1_finish(acc, tid, wave, n_tile, u, rows, gate_epoch, c_ptr, a, inter, g1_tiles, act,
                          situ_beta, situ_linear_beta)
            st(4)

    # fmt: off
    @flyc.jit
    def g2_unit(u2, tid, wave, rows, rows_in, gate_epoch, a_buf, a_scale_lds, flag_ptr, a, c_ptr, cta):
    # fmt: on
        def st(slot):
            if const_expr(stamps):
                stamp(tid, a["stamps"], cta, slot)

        n_tile2 = u2 >> fx.Int32(1)
        kh2 = u2 & fx.Int32(1)
        cnt = a["cnt"]
        wait_g1 = functools.partial(_sh_wait_ready, tid, cnt + fx.Int64(SH_CNT_READY * 4), gate_epoch)
        if const_expr(g2_prefetch):
            wait_g1 = functools.partial(_sh_prefetch_then_wait, tid, a["dn_w"], n_tile2, kh2, inter, rows_in,
                                        cnt, wait_g1)
        if const_expr(stamps):
            wait_g1 = functools.partial(_sh_hook_then_stamp, wait_g1, st, 5)
        ld2 = _loaders(K=inter, w_addr=a["dn_w"], s_addr=a["dn_s"], x_addr=a["mid"], xs_addr=a["mid_scale"],
                       load_cm=A_LOAD_CM, b_cm=0 if g2_prefetch else 3)
        acc2 = _sh_k_loop(n_tile2 * fx.Int32(SH_TILE_N) + wave * fx.Int32(SH_TILE_N // 4),
                          kh2 * fx.Int32(g2_k_iters), rows, *ld2, a_buf, a_scale_lds, g2_k_iters, la_g2,
                          wait_g1)
        st(6)
        slot2 = fx.Int32(g1_units) + u2
        second2 = _sh_arrive(acc2, tid, slot2, a["part"],
                             cnt + fx.Int64((fx.Int32(SH_CNT_G2) + n_tile2) * fx.Int32(4)), flag_ptr)
        if second2 == fx.Int32(1):
            _sh_g2_finish(acc2, tid, wave, n_tile2, slot2, rows, c_ptr, a, hidden)
        st(7)

    # fmt: off
    @flyc.jit
    def shared_tail(tid, ticket, rows_in, gate_epoch, a_buf, a_scale_lds, flag_ptr, a, cta, x_addr):
    # fmt: on
        """GEMM1 (tail_g1) and GEMM2 unit `ticket` on a CTA the combine does not take as a reducer
        (ticket < tail_ctas)."""
        rows = (rows_in < fx.Int32(SH_ROWS)).select(rows_in, fx.Int32(SH_ROWS))
        if const_expr(skip):
            rows = fx.Int32(0)
        wave = fx.Int32(rocdl.readfirstlane(T.i32, tid // fx.Int32(64)))
        c_ptr = fx.recast_iter(fx.Float32, a_buf.ptr)
        # The combine's ticket broadcast lives in LDS.
        fx.barrier()
        if const_expr(tail_g1):
            if (rows > fx.Int32(0)) & (ticket < fx.Int32(g1_units)):
                g1_unit(ticket, tid, wave, rows, gate_epoch, a_buf, a_scale_lds, flag_ptr, a, c_ptr, x_addr, cta, None)
        if (rows > fx.Int32(0)) & (ticket < fx.Int32(g2_units)):
            g2_unit(ticket, tid, wave, rows, rows_in, gate_epoch, a_buf, a_scale_lds, flag_ptr, a, c_ptr, cta)

    return shared_expert, (shared_tail if tail_g2 else None)



def shared_weight_layout(w_q, w_s):
    """Kernel layout of one shared-expert MXFP4 weight [N, K / 2] with E8M0 scales [N, K / 32]: what
    AiterMxfp4OnlineLinearMethod.quantize_ stores (gate_up is [gate rows; up rows])."""
    from aiter.ops.shuffle import shuffle_scale, shuffle_weight

    n, k2 = w_q.shape
    assert n % 256 == 0 and k2 % 128 == 0 and w_s.shape == (n, k2 // 16)
    return (shuffle_weight(w_q.view(torch.uint8).contiguous(), layout=(16, 16)).contiguous(),
            shuffle_scale(w_s.view(torch.uint8).contiguous()).contiguous())
