# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx950 varlen attention for large MiMo prefill and mixed batches.

out[t, h] = softmax_j(scale * q[t, h] . k[j, h // 16]) @ v[j, h // 16], causal
bottom-right per sequence. bf16 q/out, bf16 or e4m3 k/v, Q/K head dim 192,
V/out head dim 128, 16 query heads on one KV head, a linear KV cache
[blocks, page, 1, dim] of 128-token pages. The router selects it on a 256-CU
device when some context reaches 4096 tokens and the host capacity estimate
(``workspace_requirements``) reaches one query block per CU. The planner then
splits only the selected tail blocks; the rest write directly to ``out``.

Each sequence's queries split into blocks of _QUERY_BLOCK (16): 16 queries x 16
heads = 256 rows. A call launches, in order:

1. the query map (``pa_decode_plan.build_query_block_map``): the blocks, longest
   context first;
2. the plan (compile_plan): one task per block, except the TAIL_ROWS shortest,
   dispatched last, which split into up to TAIL_SPLIT tasks; it also zeroes the
   tile kernel's task ticket;
3. the tile kernel (compile_tile_kernel): persistent CTAs that take tasks in plan
   order through an atomic ticket. A task loads Q and the first KV tiles, then
   each 64-token tile i runs the online softmax of tile i (issuing a later tile's
   DMA between its exp2s), PV of tile i and QK of tile i + 1. Unsplit blocks store
   normalized bf16 rows to ``out``; split ones store FP32 partials;
4. the tail reducer (compile_tail_reduce), which merges the split blocks'
   partials into ``out``.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.compiler.protocol import dsl_size_of
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import ReductionOp, T

from aiter.aot.flydsl.aot_launch import aot_factory
from aiter.jit.utils.lds_capacity import get_lds_capacity_bytes

from .kernels.pa_decode_plan import build_query_block_map
from .kernels.tensor_shim import (
    _run_compiled,
    buf_base_i64,
    cdna_raw_buffer_resource,
    ptr_arg,
    ptr_buf_tensor,
)
from .kernels.utils import afn_rcp_f32 as _rcp
from .kernels.utils import (
    any_lane,
    lds_dma_16b,
    no_packed_fp32_attrs,
    sched_barrier,
    set_priority,
)
from .kernels.utils import opaque_i32 as opaque
from .kernels.utils import permlane16_swap_i32 as permlane16_swap
from .kernels.utils import pin_vector as _pin
from .kernels.utils import uniform_i32 as uniform
from .kernels.utils import uniform_i64 as uniform64
from .unified_attention_bf16 import (
    _GQA,
    _HEAD_DIM,
    _MAX_PSEUDO_SEQS,
    _QUERY_BLOCK,
    _VALUE_DIM,
    _pseudo_capacity,
)

__all__ = ["run", "workspace_requirements"]

# (16-row tiles per wave, waves, 16-token chunks per wave): 8 waves of 32 rows, each
# on whole 64-token tiles.
LAYOUT = (2, 8, 4)
# LDS ring depth: four 40 KiB D192/V128 stages fill gfx950's 160 KiB LDS.
STAGES = 4
# FP8's 20 KiB stages would allow a deeper ring, but two bounds pin it to 4: a K
# read addresses every stage off one base, so STAGES * K_STAGE must stay under the
# 16-bit DS immediate (at most 5), and the two BF16 V slots' parity needs 4.
STAGES_FP8 = 4
# Shared BF16 V: the widen's LDS read issues after this exp, placing it after the
# last DMA so no DMA wait sits behind it.
WIDEN_READ_AT_EXP = 17
# LDS reads kept this many MFMAs ahead in the PV + QK phase. The phase has
# (NB + KK) * CH reads on BF16 and CH * KK // 2 + NB * CH when widening FP8, so
# the FP8 lead is shorter to keep the same fraction of the phase covered.
LDS_READ_LEAD = 10
LDS_READ_LEAD_FP8 = 8
# Issue this many of PV's leading V blocks in the softmax phase: the tile's own
# stage landed before the previous step's QK and is refilled only later, so the
# data is there to read. Only native FP8 PV does this; the widening path reads V
# from the shared BF16 slot, which is not the ring and is not free to read early.
EARLY_V_BLOCKS = 2
# Each tile's K/V DMA is split over all 8 waves (3 K + 2 V loads each), issued
# after the exp2 of these softmax values (0 .. M * CH * 4 - 1).
DMA_AFTER_EXP = (1, 7, 13, 19, 25)
# FP8 halves the bytes, so 3 loads each: K, V, and a second K share that only
# waves 0-3 have data for. Waves 4-7 issue an empty load in its place so every
# wave reaches the same vmcnt, which is what the partial waits below count.
DMA_AFTER_EXP_FP8 = (1, 9, 17)

# E4M3 range and the smallest Q scale of the per-row Q quantization both FP8
# QK paths use (two E4M3 terms by default, one under fp8_mfma).
FP8_MAX = 448.0
MIN_NORMAL_F32 = 1.17549435e-38

LDS_BYTES = get_lds_capacity_bytes("gfx950")
WAVE = 64
LOG2E = 1.4426950408889634

KV_COMPUTE_BLOCK = 256
# The TAIL_ROWS shortest live blocks, dispatched last, split into up to TAIL_SPLIT
# tasks each, so the last CTAs to finish run short tasks.
TAIL_ROWS = 64
TAIL_SPLIT = 4
# A tail block gets one task per TAIL_MIN_PIECE 256-token plan tiles (at least
# one): extra tasks on short blocks cost more prologue and epilogue than they
# balance.
TAIL_MIN_PIECE = 8
# Planner LDS for its scan and reduction.
_PLAN_SCAN_LDS_BYTES = 512

TILE = 64
# Lazy rescale on each lane's tile sum of P instead of a per-tile row max: the
# reference moves only when a lane's sum of P for a row passes 2**SUM_LOG2 (so
# every P <= 2**SUM_LOG2, which BF16 P and f32 l and O hold), and the max is
# computed only inside that branch.
SUM_LOG2 = 8
# Interleaved partial chains of each row's tile sum: more chains shorten the
# dependent add chain, fewer hold fewer live VGPRs.
SUM_CHAINS = 2
SUM_CHAINS_FP8 = 4
SUM_LIMIT = float(2**SUM_LOG2)
# Marks a row that has not seen a visible key. Finite, because the two-term FP8
# QK seeds its accumulator with the reference and recovers the raw maximum by
# subtracting it, which infinity or NaN would destroy. Being finite it is also a
# value a real reference could take, so rescale steps a reference landing on it
# to NREF_SET, one ULP up, which keeps "unset" a state no row reaches by
# accident. The step is part of the reference, not a correction applied after
# it: every rescale normalizes the running l and O against the value it is
# about to store, so a tile's terms and the terms already accumulated always
# share one reference.
NREF_UNSET = float(2.0**12)
NREF_SET = NREF_UNSET + 2.0**-11  # one float32 ULP at 2**12


def shared_ptr(elem_ty):
    """LDS pointer type of elem_ty with its element alignment (a byte-base recast drops it)."""
    return fx.PointerType.get(
        elem_ty.ir_type, fx.AddressSpace.Shared, dsl_size_of(elem_ty)
    )


def fp8_words(vf32):
    """f32 values (a multiple of 4) as E4M3 (RNE), four to an i32 word.

    The low pair occupies the word's low bytes. The MFMA reads those bytes by
    position, so the order is part of the contract and not an implementation
    detail.

    The packed ROCDL op does the conversion rather than the typed
    ``Vector.to(Float8E4M3FN)``. On the FlyDSL this package pins, the typed
    form traces but does not reach machine code: the ``arith.truncf`` it emits
    for ``vector<8xf32>`` to ``vector<8xf8E4M3FN>`` has no LLVM translation,
    so every optimized FP8 kernel fails to build. Tracing alone does not show
    this; it appears when a kernel is exported. Revisit only against a FlyDSL
    that lowers that vector truncation.
    """
    words = []
    for i in range_constexpr(vf32.shape[0] // 4):
        b = i * 4
        # The first conversion writes only the low half; the second overwrites
        # the high half, so the seed value is dead and any constant will do.
        lo = fx.rocdl.cvt_pk_fp8_f32(T.i32, vf32[b], vf32[b + 1], fx.Int32(0), False)
        words.append(fx.rocdl.cvt_pk_fp8_f32(T.i32, vf32[b + 2], vf32[b + 3], lo, True))
    return fx.Vector.from_elements(words, dtype=fx.Int32)


# --- tile kernel ----------------------------------------------------------------
#
# One CTA owns a task's query block (256 rows) and streams 64-token
# K/V tiles into an LDS ring by async DMA. Wave w owns rows [32 w, 32 w + 32) as
# M = 2 16-row tiles and all 64 tokens of each tile. Waves 0-3 and 4-7 form two
# groups, one wave of each per SIMD, that run one phase apart (see stagger_step).
# Each wave keeps its own online softmax, and P stays in registers (the QK
# accumulator layout is PV's B operand). Query lengths that do not fill the block
# pad it; padded rows are computed but never stored.


@aot_factory("unified_attention_varlen_tile")
@cache
def compile_tile_kernel(block_size, softmax_scale, kv_dtype="bf16", fp8_mfma=False):
    """The tile kernel's launch for one page size, scale and KV dtype.

    The launch reads an int32 [blocks, 4] query map of (first query row,
    block-table row, valid queries, unused) per query block; queries at or past
    the valid count repeat the last one and are not stored.

    ``kv_dtype`` "fp8" takes float8_e4m3fn K/V and the launch's ``k_scale`` and
    ``v_scale`` FP32 device scalars (unread for "bf16"): the K descale joins the
    softmax scale and the V descale the output normalization. V is widened to
    BF16 after its LDS read (exact), but QK runs as scaled E4M3 MFMAs on
    unwidened K. For that, each Q row is scaled by its own power of two and
    split into a rounded E4M3 value and a rounded residual; the K windows
    repeat the matching K terms, and E8M0 restores the row's scale. The two
    terms add mantissa and not exponent range, so a Q row's components far
    below the one that sets its scale reach neither term, whatever the cache
    holds. The generic, window and decode routes widen both K and V and leave
    Q in BF16 instead.

    ``fp8_mfma`` instead takes one E4M3 Q term, quantizes P to E4M3 and runs
    PV as E4M3 MFMAs. It is experimental: P is cast without a per-row scale,
    and since every P is at most ``2**SUM_LOG2`` while E4M3 holds 448, there is
    no room to lift it. A probability far enough below its row's peak therefore
    reaches the numerator as zero while the FP32 ``l`` still counts it, which
    empties a sharply attending row whose mass sits in a long tail.
    """
    assert block_size >= TILE and block_size & (block_size - 1) == 0
    assert kv_dtype in ("bf16", "fp8")
    KV_IS_FP8 = kv_dtype == "fp8"
    assert KV_IS_FP8 or not fp8_mfma
    USE_NATIVE_FP8_QK_PV = fp8_mfma
    # Exactly three modes compile: BF16 KV, FP8 KV without the native path, and
    # FP8 KV with it. The middle one does two separable things, so it gets a name
    # per half and each use says which it means. QK scales Q per row and splits
    # it into two E4M3 terms against unwidened K; for PV, each wave widens 1/8 of
    # a tile's V into a shared BF16 slot once, instead of every wave widening the
    # whole V tile, and PV then reads BF16 V.
    USE_TWO_TERM_FP8_QK = KV_IS_FP8 and not USE_NATIVE_FP8_QK_PV
    USE_SHARED_BF16_V = USE_TWO_TERM_FP8_QK
    # The shared slot is not the ring, so it needs no early V reads.
    EV_BLOCKS = EARLY_V_BLOCKS if USE_NATIVE_FP8_QK_PV else 0
    NCH = SUM_CHAINS_FP8 if KV_IS_FP8 else SUM_CHAINS
    assert NCH in (2, 4)
    STAGES = STAGES_FP8 if KV_IS_FP8 else globals()["STAGES"]
    VB_ROW = _VALUE_DIM * 2
    VB_SLOT = 64 * VB_ROW
    SHARED_V_BYTES = 2 * VB_SLOT if USE_SHARED_BF16_V else 0
    assert (
        not USE_SHARED_BF16_V or STAGES == 4
    ), "the unrolled steps give the slot parity"
    # Tiles in flight past the one a wait needs: LEAD - 2 (one at STAGES 4).
    INF = STAGES - 3
    D, DV, GQA, QLEN = _HEAD_DIM, _VALUE_DIM, _GQA, _QUERY_BLOCK
    M, R, CH = LAYOUT
    SLOT_TOKENS = 16 * CH
    S = TILE // SLOT_TOKENS
    NWAVES = R * S
    assert NWAVES == 8 and S == 1, "two groups of one wave per SIMD on whole tiles"
    ROWS = QLEN * GQA
    assert R * M * 16 >= ROWS, "layout must cover every query row"

    KV_BYTES = 1 if KV_IS_FP8 else 2
    K_ROW = D * KV_BYTES
    V_ROW = DV * KV_BYTES
    K_CPR = K_ROW // 16
    V_CPR = V_ROW // 16
    K_STAGE = TILE * K_ROW
    V_STAGE = TILE * V_ROW
    STAGE = K_STAGE + V_STAGE
    LEAD = STAGES - 1
    KK = D // 32
    NB = DV // 16
    TILES_PER_PLAN = KV_COMPUTE_BLOCK // TILE
    if KV_IS_FP8:
        # 20 KiB stages: the K stages in [0, 48 KiB), the V stages in [48 KiB,
        # 80 KiB). A K read is one resident base plus an immediate below 2**16
        # for every stage; V keeps one base per nb, the stage in the immediate.
        # A tile's 12 K and 8 V wave loads give each of the 8 waves 3 slots
        # (waves 0-3: 2 K + 1 V, waves 4-7: 1 K + 1 V + one empty load into the
        # 1 KiB scratch past the ring), so every wave keeps one vmcnt per tile.
        assert D % 64 == 0, "a K read covers two 32-dim MFMA steps"
        # The shared slot: two BF16 V tiles (16 KiB each) in [0, 32 KiB), FP8 ring above.
        K_BASE, V_BASE, K_STRIDE, V_STRIDE = (
            SHARED_V_BYTES,
            SHARED_V_BYTES + STAGES * K_STAGE,
            K_STAGE,
            V_STAGE,
        )
        SCRATCH = SHARED_V_BYTES + STAGES * STAGE
        # The ticket word (last) stays clear of the scratch.
        total_bytes = SCRATCH + WAVE * 16 + 16
        assert V_BASE % 128 == 0 and V_STRIDE % 128 == 0
        assert (STAGES - 1) * K_STRIDE + K_STAGE <= 1 << 16
        assert (STAGES - 1) * V_STRIDE + V_STAGE <= 1 << 16
    else:
        total_bytes = STAGES * STAGE
        # The ring is split by operand: the four V stages contiguous in [0, 64
        # KiB) (stage s at 16 KiB s), the four K stages in [64 KiB, 160 KiB)
        # (stage s at 64 KiB + 24 KiB s). Every V read is then one resident base
        # per nb plus an immediate below 2**16, and K stages {0, 1} / {2, 3} each
        # share one base per K half (see stage_bases).
        K_BASE, V_BASE, K_STRIDE, V_STRIDE = STAGES * V_STAGE, 0, K_STAGE, V_STAGE
        assert (
            STAGES * V_STAGE <= 1 << 16
        ), "every V read must be base + a 16-bit DS offset"
        # The XOR bases need stage strides and bases with no bits below 8 KiB (the
        # swizzle flips bits 4-7).
        assert all(x % 8192 == 0 for x in (K_BASE, V_BASE, K_STRIDE, V_STRIDE))
    scale_log2 = float(softmax_scale) * LOG2E

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.Int32, total_bytes // 4, 16]

    kernel_name = (
        f"pa_decode_pingpong_persist_kv{kv_dtype}{'mfma' if USE_NATIVE_FP8_QK_PV else ''}"
        f"_d{D}_v{DV}_bs{block_size}"
        f"_gqa{GQA}_mtp{QLEN}_m{M}r{R}c{CH}_s{STAGES}{'_wv' if USE_SHARED_BF16_V else ''}_direct"
    )
    # Online-softmax state: [m (M), l (M), O (M * NB)].
    STATE = 2 * M + M * NB

    @flyc.jit
    def _task(
        lds,
        pmax_ptr: fx.Pointer,
        psum_ptr: fx.Pointer,
        pout_ptr: fx.Pointer,
        query_ptr: fx.Pointer,
        key_cache_ptr: fx.Pointer,
        value_cache_ptr: fx.Pointer,
        block_tables_ptr: fx.Pointer,
        query_map_ptr: fx.Pointer,
        max_blocks_per_seq: fx.Int32,
        stride_q_row: fx.Int32,
        stride_q_head: fx.Int32,
        seq: fx.Int32,
        start: fx.Int32,
        end: fx.Int32,
        context: fx.Int32,
        slot: fx.Int32,
        out_ptr: fx.Pointer,
        reduce_ptr: fx.Pointer,
        ticket_ptr: fx.Pointer,
        k_scaled: fx.Float32,
        v_scale: fx.Float32,
    ):
        """One task: query block seq against KV tiles [start, end) * TILES_PER_PLAN.
        k_scaled: the softmax scale times the K descale, in the log2 domain, and
        v_scale the V descale (FP8 only)."""
        qk_scale = k_scaled if const_expr(KV_IS_FP8) else fx.Float32(scale_log2)
        tid = fx.Int32(fx.thread_idx.x)
        warp = uniform(tid // WAVE)
        lane = tid % WAVE
        # Explicit MFMA operand-B lane coordinates: four 16-lane groups and
        # one row within each group. Layout algebra would add a transform
        # between the buffer loads and this fixed staggered MFMA schedule.
        g = lane // 16
        l16 = lane % 16
        # The wave's token slot and row block. ts is always 0 and rb the wave, but
        # spelling them out keeps LLVM's register allocation of the fast schedule.
        ts = warp // R
        rb = warp % R
        grp = warp // (NWAVES // 2)  # waves 0-3 and 4-7 run one phase apart
        neg_inf = fx.Float32(float("-inf"))
        zero = fx.Float32(0.0)
        # Query of each of the wave's M tiles; padded tiles reuse the last query.
        queries = [rb * M + m for m in range_constexpr(M)]
        qmap = fx.ptr_load(
            fx.add_offset(fx.recast_iter(fx.Int32, query_map_ptr), seq * 4),
            result_type=fx.Vector.make_type(4, fx.Int32),
        )
        first_row = uniform(fx.Int32(qmap[0]))
        table_seq = uniform(fx.Int32(qmap[1]))
        valid = uniform(fx.Int32(qmap[2]))

        def load_q():
            """Q as QK's B operand: lane (g, l16) holds head l16, dims 32 kk + 8 g."""
            q_buf = ptr_buf_tensor(query_ptr, fx.BFloat16)
            q_tiled = fx.logical_divide(q_buf, fx.make_layout(1, 1))
            q_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)
            q_reg = fx.make_rmem_tensor(fx.make_layout(8, 1), fx.BFloat16)
            # kk -> the fragment's dim offset within a row, the lane's own
            # 16 g (FP8) or 8 g (BF16) apart. FP8 reads the dims a K read
            # holds, 64 (kk // 2) + 8 (kk % 2), which is that split written as
            # shape and stride; BF16 reads the flat 32 kk. Keeping g out of the
            # map adds it once per row and leaves each fragment's offset the
            # compile-time constant a buffer load takes as an immediate.
            dim_map = (
                fx.make_layout((2, KK // 2), stride=(8, 64))
                if const_expr(KV_IS_FP8)
                else fx.make_layout(KK, stride=32)
            )
            q_ops = []
            for m in range_constexpr(M):
                q_idx = queries[m]
                q_idx = (q_idx < valid).select(q_idx, valid - 1)
                q_row = first_row + q_idx
                row_elem = q_row * stride_q_row + l16 * stride_q_head
                row_elem = row_elem + g * (16 if KV_IS_FP8 else 8)
                ops_m = []
                for kk in range_constexpr(KK):
                    # The map is all-static, so read the offset back as a
                    # Python int: it has to stay a constant to ride in the
                    # load's immediate rather than become address arithmetic.
                    dim = fx.crd2idx(kk, dim_map).to_py_value()
                    fx.copy(q_atom, fx.slice(q_tiled, (None, row_elem + dim)), q_reg)
                    ops_m.append(fx.Vector(fx.memref_load_vec(q_reg)))
                q_ops.append(ops_m)
            return q_ops

        q_ops = load_q()
        qk_scales = [qk_scale] * M
        # E8M0 B scales of the hi/lo QK (unit unless set below).
        q_e8m0 = [fx.Int32(127)] * M
        # True where QK's accumulator starts at the row's exp2 addend, so the
        # scores are the exp2 arguments.
        QK_ADDEND = USE_TWO_TERM_FP8_QK
        if const_expr(KV_IS_FP8):
            # Each row in E4M3 scaled by absmax / 448 (floored at the smallest
            # normal f32), the scale folded into the row's score scale.
            for m in range_constexpr(M):
                units = [fx.Vector(op).to(fx.Float32) for op in q_ops[m]]
                absmax = fmath.absf(units[0]).reduce(ReductionOp.MAX)
                for u in units[1:]:
                    absmax = fx.maxnumf(absmax, fmath.absf(u).reduce(ReductionOp.MAX))
                for sh in (16, 32):
                    absmax = fx.maxnumf(
                        absmax, fx.Float32(fx.gpu.shuffle_xor(absmax, sh, WAVE))
                    )
                if const_expr(USE_NATIVE_FP8_QK_PV):
                    q_scale = fx.maxnumf(
                        absmax * fx.Float32(1.0 / FP8_MAX), fx.Float32(MIN_NORMAL_F32)
                    )
                    inv = fx.full(8, fx.Float32(_rcp(q_scale)), fx.Float32)
                else:
                    # The score scale folds into Q; the rest is a power of two
                    # 2**(E - 126) >= absmax * scale / 448, applied by the MFMA's
                    # E8M0 B scale (E + 1), so QK yields exp2 arguments directly.
                    r = fx.maxnumf(
                        absmax * qk_scale * fx.Float32(1.0 / FP8_MAX),
                        fx.Float32(MIN_NORMAL_F32),
                    )
                    rbits = fx.Vector.from_elements([r], dtype=fx.Float32).bitcast(
                        fx.Int32
                    )[0]
                    ex = fx.Int32(rbits) >> fx.Int32(23)
                    q_e8m0[m] = ex + fx.Int32(1)
                    ibits = (fx.Int32(253) - ex) << fx.Int32(23)
                    inv2 = fx.Vector.from_elements([ibits], dtype=fx.Int32).bitcast(
                        fx.Float32
                    )[0]
                    inv = fx.full(8, qk_scale * fx.Float32(inv2), fx.Float32)
                    q_scale = None
                if const_expr(USE_NATIVE_FP8_QK_PV):
                    q_ops[m] = [fp8_words(u * inv).bitcast(fx.Int64)[0] for u in units]
                else:
                    # Q = hi + lo, both E4M3 (about 8 significant bits, as BF16):
                    # QK runs as three 16x16x128 E4M3 MFMAs over [K, K] .
                    # [Q_hi, Q_lo], K read from LDS with no widening. K words
                    # 4p .. 4p + 3 (read p) hold Q's kk = 2p, 2p + 1.
                    hi = []
                    lo = []
                    for u in units:
                        us = u * inv
                        hw = fp8_words(us)
                        # Decode the rounded high term before forming the
                        # residual: widening back is exact, so what is left is
                        # the part of the row that term did not carry.
                        #
                        # This unpack must stay the raw op. The typed cast
                        # yields the same bytes for a given word but not the
                        # same kernel output here, so the two are not
                        # interchangeable at this site; FP8 prefill accuracy is
                        # what a swap breaks.
                        back = []
                        for i in range_constexpr(2):
                            for sel in (False, True):
                                pr = fx.Vector(
                                    fx.rocdl.cvt_pk_f32_fp8(
                                        T.vec(2, T.f32), fx.Int32(hw[i]).ir_value(), sel
                                    )
                                )
                                back += [pr[0], pr[1]]
                        res = us - fx.Vector.from_elements(back, dtype=fx.Float32)
                        hi.append(hw)
                        lo.append(fp8_words(res))
                    wins = [
                        [hi[0], hi[1], hi[2], hi[3]],
                        [lo[2], lo[3], hi[4], hi[5]],
                        [lo[4], lo[5], lo[0], lo[1]],
                    ]
                    q_ops[m] = [
                        fx.Vector.from_elements(
                            [v[i] for v in win for i in range_constexpr(2)],
                            dtype=fx.Int32,
                        )
                        for win in wins
                    ]
                qk_scales[m] = (
                    qk_scale * q_scale
                    if const_expr(USE_NATIVE_FP8_QK_PV)
                    else fx.Float32(1.0)
                )

        k_base = buf_base_i64(key_cache_ptr)
        v_base = buf_base_i64(value_cache_ptr)
        bt = ptr_buf_tensor(block_tables_ptr, fx.Int32)

        t_begin = start * TILES_PER_PLAN
        ctx_tiles = (context + (TILE - 1)) // TILE
        t_end_plan = end * TILES_PER_PLAN
        t_end = (t_end_plan < ctx_tiles).select(t_end_plan, ctx_tiles)
        # Tiles below t_split hold no position past any query's causal bound.
        unmasked = context - (valid - 1)
        unmasked = (unmasked > 0).select(unmasked, 0) // TILE
        t_split = (unmasked < t_end).select(unmasked, t_end)
        t_split = (t_split > t_begin).select(t_split, t_begin)

        # Each wave's DMA share of a tile: K8 K and V8 V loads of 16 bytes a lane,
        # TILE_LOADS in all (its vmcnt).
        #
        # The pipeline waits with vmcnt(TILE_LOADS) or vmcnt(2 * TILE_LOADS): the
        # newest one or two tiles' shares stay in flight and every older share has
        # landed in LDS. That holds because a wave's vector-memory operations
        # decrement vmcnt in issue order (CDNA4 ISA guide, section 4.4: "Memory
        # reads and writes return in the order they were issued, including mixing
        # reads and writes"), and an LDS-DMA load decrements it once its data is in
        # LDS (LLVM's SIInsertWaitcnts waits for gfx950 LDS DMA the same way, with
        # partial vmcnt). FLAT-encoded instructions can complete out of order
        # (section 10.2.1), so the task's work-info, query-map and reduce-info loads
        # and its ticket atomic drain with vmcnt(0) before the first DMA or after
        # the last wait; keep any other such access out of the tile loop. The
        # counter is per wave, so each wave waits for its own share and the
        # s_barrier after the wait releases a stage once every wave has.
        if const_expr(KV_IS_FP8):
            TILE_LOADS = 3
            dma_after_exp = DMA_AFTER_EXP_FP8
        else:
            K8 = TILE * K_CPR // WAVE // NWAVES
            V8 = TILE * V_CPR // WAVE // NWAVES
            assert (
                K8 * WAVE * NWAVES == TILE * K_CPR
                and V8 * WAVE * NWAVES == TILE * V_CPR
            )
            TILE_LOADS = K8 + V8
            dma_after_exp = DMA_AFTER_EXP
        # Every vmcnt(TILE_LOADS) wait counts all of a tile's loads as issued.
        assert len(dma_after_exp) == TILE_LOADS
        assert max(dma_after_exp) < M * CH * 4

        # A stage holds a token's K (V) row as 16-byte chunks, chunk c at
        # c ^ swizzle(token): the XOR spreads the read lanes over the LDS banks.
        # Rows of 24 chunks are not a power of two, so no SwizzleType.
        if const_expr(KV_IS_FP8):
            # K: token bits 1 and 2, which spread a read's lanes over the banks
            # without taking it outside the aligned four chunks it covers. V
            # adds token bit 4, which is what separates the eight rows one
            # transpose read gathers (see v_lds) onto distinct chunks.
            def k_swizzle(tok):
                return (tok >> 1) & 3

            def v_swizzle(tok):
                return ((tok >> 1) & 3) | (((tok >> 4) & 1) << 2)

        else:

            def k_swizzle(tok):
                return (tok >> 1) & 7

            def v_swizzle(tok):
                return (tok & 7) << 1

        # DMA copy i of a stage writes LDS bytes [1024 i, 1024 i + 1024); lane l
        # fetches the global chunk the swizzle stores at chunk 64 i + l.
        def dma_offset(copy, cpr, tok_bytes, swizzle):
            pos = copy * WAVE + lane
            tok = pos // cpr
            return tok * tok_bytes + ((pos % cpr) ^ swizzle(tok)) * 16

        def dma_offsets(copies, cpr, tok_bytes, swizzle):
            return [
                dma_offset(warp * copies + j, cpr, tok_bytes, swizzle)
                for j in range_constexpr(copies)
            ]

        if const_expr(KV_IS_FP8):
            # Slots: K copy warp, V copy warp, then K copy 8 + warp on waves 0-3;
            # waves 4-7 read past any bound there (zeros, no traffic) into the
            # scratch.
            k_extra = warp < 4
            k_copy2 = 8 + (warp & 3)
            k_voff = [
                dma_offset(warp, K_CPR, K_ROW, k_swizzle),
                k_extra.select(
                    dma_offset(k_copy2, K_CPR, K_ROW, k_swizzle), fx.Int32(1 << 30)
                ),
            ]
            v_voff = [dma_offset(warp, V_CPR, V_ROW, v_swizzle)]
        else:
            k_voff = dma_offsets(K8, K_CPR, K_ROW, k_swizzle)
            v_voff = dma_offsets(V8, V_CPR, V_ROW, v_swizzle)

        page_shift = (block_size // TILE).bit_length() - 1

        def zext(x):
            return fx.Int64(x) & fx.Int64(0xFFFFFFFF)

        TPP = block_size // TILE  # tiles per page
        # Per task, for the loop's DMA: each load's LDS offset within a stage (so
        # its m0 is one add) and the DMA bound. A lane's offset is row * ROW + chunk
        # (one KV head), so the bound is rows * ROW with rows = clamp(lim - tok0, 0,
        # TILE); lim = min(context, t_end * TILE) also empties tiles past t_end.
        if const_expr(KV_IS_FP8):
            lds8_k = [
                uniform(fx.Int32(K_BASE + copy * (WAVE * 16)))
                for copy in (warp, k_copy2)
            ]
            lds8_v = [uniform(fx.Int32(V_BASE + warp * (WAVE * 16)))]
        else:
            lds8_k = [
                uniform(fx.Int32(K_BASE + (warp * K8 + j) * (WAVE * 16)))
                for j in range_constexpr(K8)
            ]
            lds8_v = [
                uniform(fx.Int32(V_BASE + (warp * V8 + j) * (WAVE * 16)))
                for j in range_constexpr(V8)
            ]
        lim = uniform((context < t_end * TILE).select(context, t_end * TILE))

        def load_phys(tile):
            """The block table's page of tile, clamped to the last tile so the read
            stays in the sequence's row."""
            tile_c = (tile < t_end).select(tile, t_end - 1)
            # Wave-uniform, so an s_buffer_load into an SGPR.
            return fx.rocdl.s_buffer_load(
                fx.get_iter(bt), table_seq * max_blocks_per_seq + (tile_c >> page_shift)
            )

        def load_kv_tile(rs, lds_off, voff):
            """One LDS DMA of this wave's share of a K or V tile: 16 bytes a lane from
            voffset voff of rs to LDS lds_off. cdna4.BufferLoadAsyncLDS128b takes a
            tensor view, which would rebuild the V# the caller hoists per task."""
            dst = fx.to_llvm_ptr(
                fx.recast_iter(
                    shared_ptr(fx.Int32), fx.add_offset(lds, fx.make_int_tuple(lds_off))
                )
            )
            lds_dma_16b(rs, dst, voff)

        def kv_tile_loads_lean(tile, stage, phys):
            """This wave's share of tile's K/V DMA into stage from page phys (read a
            step ahead), one thunk per load."""
            # The tile's index among all page tiles: the in-page tile offset rides
            # the page multiply.
            ptile = phys if TPP == 1 else phys * TPP + (tile & (TPP - 1))
            loads = []
            rows = lim - tile * TILE
            rows = (rows < TILE).select(rows, TILE)

            def operand_loads(base, row, voffs, copies, lds8, stage_off):
                # Clamped at 0 after the multiply: a min/max pair on rows becomes a
                # VALU v_med3.
                nrec = rows * row
                nrec = uniform((nrec > 0).select(nrec, 0))
                rs = cdna_raw_buffer_resource(
                    uniform64(base + zext(ptile) * (row * TILE)), nrec
                )
                for j in range_constexpr(copies):
                    loads.append(
                        lambda j=j: load_kv_tile(rs, stage_off + lds8[j], voffs[j])
                    )
                return rs

            if const_expr(KV_IS_FP8):
                rs_k = operand_loads(k_base, K_ROW, k_voff, 1, lds8_k, stage * K_STRIDE)
                operand_loads(v_base, V_ROW, v_voff, 1, lds8_v, stage * V_STRIDE)
                k2_dst = uniform(
                    k_extra.select(
                        fx.Int32(stage * K_STRIDE) + lds8_k[1], fx.Int32(SCRATCH)
                    )
                )
                loads.append(lambda: load_kv_tile(rs_k, k2_dst, k_voff[1]))
            else:
                operand_loads(k_base, K_ROW, k_voff, K8, lds8_k, stage * K_STRIDE)
                operand_loads(v_base, V_ROW, v_voff, V8, lds8_v, stage * V_STRIDE)
            return loads

        def kv_tile_loads(tile, stage, ok):
            """kv_tile_loads_lean reading its own page: past t_end (ok false) the
            table index is clamped and the loads read nothing."""
            phys = load_phys(tile)
            tok0 = tile * TILE
            row_idx = tok0 & (block_size - 1)
            left = context - tok0
            rows_m1 = (left < TILE).select(left, TILE) - 1
            loads = []

            def operand_loads(base, row, voffs, copies, lds_off):
                addr = uniform64(
                    base + zext(phys) * (block_size * row) + zext(row_idx * row)
                )
                nrec = uniform(ok.select(rows_m1 * row + row, 0))
                rs = fx.rocdl.get_buffer_rsrc(
                    fx.get_iter(ptr_buf_tensor(addr, num_records_bytes=fx.Int64(nrec)))
                )
                if const_expr(KV_IS_FP8):
                    loads.append(
                        lambda: load_kv_tile(rs, lds_off + warp * (WAVE * 16), voffs[0])
                    )
                else:
                    for j in range_constexpr(copies):
                        loads.append(
                            lambda j=j: load_kv_tile(
                                rs,
                                lds_off + (warp * copies + j) * (WAVE * 16),
                                voffs[j],
                            )
                        )
                return rs

            if const_expr(KV_IS_FP8):
                rs_k = operand_loads(
                    k_base, K_ROW, k_voff, 1, K_BASE + stage * K_STRIDE
                )
                operand_loads(v_base, V_ROW, v_voff, 1, V_BASE + stage * V_STRIDE)
                k2_dst = uniform(
                    k_extra.select(
                        fx.Int32(stage * K_STRIDE) + lds8_k[1], fx.Int32(SCRATCH)
                    )
                )
                loads.append(lambda: load_kv_tile(rs_k, k2_dst, k_voff[1]))
            else:
                operand_loads(k_base, K_ROW, k_voff, K8, K_BASE + stage * K_STRIDE)
                operand_loads(v_base, V_ROW, v_voff, V8, V_BASE + stage * V_STRIDE)
            return loads

        for s in range_constexpr(STAGES - 1):
            # Always issued (empty past t_end), so the prologue's vmcnt counts hold.
            # Group 0 issues tile 2 itself in its first step.
            if const_expr(s == STAGES - 2):
                if grp == 1:
                    for load in kv_tile_loads(
                        fx.Int32(t_begin + s), s, fx.Int32(t_begin + s) < t_end
                    ):
                        load()
            else:
                for load in kv_tile_loads(
                    fx.Int32(t_begin + s), s, fx.Int32(t_begin + s) < t_end
                ):
                    load()

        # Loop-invariant LDS read offsets within a stage.
        kq = l16 // 4
        qq = l16 % 4
        k_tok = ts * SLOT_TOKENS + l16
        if const_expr(KV_IS_FP8):
            # One 16-byte read per step pair p: chunk 4p + g of token l16, the
            # swizzle staying inside the aligned four, so p, the chunk and the
            # stage ride the immediates over one K base (all below 64 KiB).
            k_lds = [K_BASE + k_tok * K_ROW + (g ^ k_swizzle(l16)) * 16]
            k_imm = [
                [c * 16 * K_ROW + p * 64 for p in range_constexpr(KK // 2)]
                for c in range_constexpr(CH)
            ]
            # Transpose reads: the group's lane pair (2r, 2r + 1) supplies row r,
            # placed at the token whose P value is B operand element r of the
            # lane group (chunk pair tokens 4g + r % 4 + 16 (r // 4)); one chunk
            # per 16 dims, so a base per nb and pair j rides the immediates.
            rr = l16 >> 1
            v_tok = ts * SLOT_TOKENS + g * 4 + (rr & 3) + (rr >> 2) * 16
            v_lds = [
                V_BASE + v_tok * V_ROW + ((nb ^ v_swizzle(v_tok)) * 16) + (l16 & 1) * 8
                for nb in range_constexpr(NB)
            ]
            v_imm = [j * 32 * V_ROW for j in range_constexpr(CH // 2)]
            if const_expr(USE_SHARED_BF16_V):
                # Shared widening: lane q = 64 warp + lane widens 16-byte chunk
                # q & 7 of token q >> 3 into the BF16 V slot (BF16 layout and
                # swizzle), which every wave then reads as the BF16 path does.
                wq = warp * WAVE + lane
                wtok = wq >> 3
                wnb = wq & 7
                wv_src = V_BASE + wtok * V_ROW + (wnb ^ v_swizzle(wtok)) * 16
                wv_dst = wtok * VB_ROW + ((wnb * 2) ^ ((wtok & 7) << 1)) * 16
                vb_kq = g * 4 + kq
                vb_tok = ts * SLOT_TOKENS + vb_kq
                v_lds_b = [
                    vb_tok * VB_ROW
                    + ((nb * 2 + qq // 2) ^ ((vb_kq & 7) << 1)) * 16
                    + (qq % 2) * 8
                    for nb in range_constexpr(NB)
                ]
                v_imm_b = [c * 16 * VB_ROW for c in range_constexpr(CH)]
        else:
            # The swizzles see neither the chunk nor bits above 8 chunks of a K
            # row, so those become instruction immediates over 2 K and NB V bases.
            swz = k_swizzle(l16)
            k_lds = [
                K_BASE + k_tok * K_ROW + ((par * 4 + g) ^ swz) * 16
                for par in range_constexpr(2)
            ]
            k_imm = [
                [c * 16 * K_ROW + (kk // 2) * 128 for kk in range_constexpr(KK)]
                for c in range_constexpr(CH)
            ]
            vswz = v_swizzle(g * 4 + kq)
            v_tok = ts * SLOT_TOKENS + g * 4 + kq
            v_lds = [
                v_tok * V_ROW + ((nb * 2 + qq // 2) ^ vswz) * 16 + (qq % 2) * 8
                for nb in range_constexpr(NB)
            ]
            # V_BASE rides the immediates (a base plus a constant would cost LLVM
            # a third add per stage in the XOR bases).
            v_imm = [V_BASE + c * 16 * V_ROW for c in range_constexpr(CH)]
            # K stages {0, 1} read from k_lds, {2, 3} from k_lds_hi.
            k_lds_hi = [b + 2 * K_STRIDE for b in k_lds]
            # The K bases sit at or above 64 KiB: a known constant there makes
            # LLVM fold base + offset into values too wide for the 16-bit DS
            # field, which it then materializes in a VGPR per read. Hide the
            # upper base constant once per task so each per-read displacement
            # fits imm16, and mask back the 16-byte alignment the asm hides,
            # without which a K read splits into ds_read2_b64 and an address
            # add of its own.
            k_lds_hi = [opaque(b) & fx.Int32(-16) for b in k_lds_hi]
            k_lds = [opaque(b) & fx.Int32(-16) for b in k_lds]

        # Raw-score state [m (M), l (M), O (M * NB)]: m is a row-uniform reference,
        # held negated and scaled (-m_raw * scale_log2, the exp2 addend); NREF_UNSET
        # marks a row with no reference yet. Scores near zero then exponentiate to
        # inf and the tile-sum test catches them, but ones below -NREF_UNSET
        # underflow instead, so the softmax also tests the marker itself. l is per
        # lane.
        init = (
            [fx.Float32(NREF_UNSET)] * M
            + [zero] * M
            + [fx.full(4, 0.0, fx.Float32) for _ in range_constexpr(M * NB)]
        )
        limit = [context - valid + queries[m] for m in range_constexpr(M)]

        def rescale(st, lmax):
            """Move each row's reference m to its max over the row's lanes, and
            scale l and O onto that reference.

            l and O always hold their terms against the reference this returns,
            so alpha is taken against the value actually stored, after the
            marker collision is resolved. Deriving it from the unresolved
            maximum instead would shrink l and O on a rescale that leaves the
            reference where it was, once per tile and compounding."""
            out_m = []
            out_l = []
            out_o = []
            for m in range_constexpr(M):
                rmax = lmax[m]
                for sh in (16, 32):
                    rmax = fx.maxnumf(
                        rmax, fx.Float32(fx.gpu.shuffle_xor(rmax, sh, WAVE))
                    )
                ms_old = -st[m]
                cand = rmax * qk_scales[m]
                # NREF_UNSET is finite, so a row still carrying it has to take the
                # candidate outright rather than max against it: a max would pin
                # the reference above every logit of a row whose scores all sit
                # below -NREF_UNSET.
                unset = st[m] == fx.Float32(NREF_UNSET)
                visible = cand > neg_inf
                take = unset & visible
                ms_new = take.select(cand, fx.maxnumf(ms_old, cand))
                # A reference of exactly -NREF_UNSET would store the marker and
                # read as unset on the next tile, which would discard what this
                # one accumulated and leave the epilogue calling the row empty.
                # Step off the marker instead; see NREF_SET. A row whose tile
                # held no visible key keeps the marker, which is what it means.
                m_new = -ms_new
                m_new = (m_new == fx.Float32(NREF_UNSET)).select(
                    fx.Float32(NREF_SET), m_new
                )
                m_new = (unset & ~visible).select(fx.Float32(NREF_UNSET), m_new)
                alpha = fx.Float32(fx.exp2(ms_old + m_new, fastmath="fast"))
                # Nothing is accumulated against the marker, and the step down
                # from it can overflow exp2, so that row drops its l and O rather
                # than scaling them.
                alpha = take.select(zero, alpha)
                out_m.append(m_new)
                out_l.append(st[M + m] * alpha)
                alpha_b = fx.full(4, alpha, fx.Float32)
                out_o.extend(
                    st[2 * M + m * NB + nb] * alpha_b for nb in range_constexpr(NB)
                )
            return out_m + out_l + out_o

        def stage_bases(stage):
            """The K (2, FP8 1) and V (NB) LDS read bases of a stage."""
            if const_expr(KV_IS_FP8):
                # Stage offsets fit the DS immediates; a dynamic stage costs one
                # add per base.
                return [stage * K_STRIDE + b for b in k_lds], [
                    stage * V_STRIDE + b for b in v_lds
                ]
            if const_expr(isinstance(stage, int)):
                # A compile-time stage: resident bases, the stage rides the DS
                # immediates. V: one base per nb serves every stage; K: one base per
                # (par, stage // 2), 8 V + 4 K loop-invariant VGPRs.
                half = stage // 2
                ko = (stage - 2 * half) * K_STRIDE
                return [b + ko for b in (k_lds_hi if half else k_lds)], [
                    b + stage * V_STRIDE for b in v_lds
                ]
            # (b + off) ^ c == (b ^ c) + off: off has no bits below 8 KiB, c only
            # bits 5-7 (V) or 6 (K).
            kb0 = stage * K_STRIDE + k_lds[0]
            vb0 = stage * V_STRIDE + v_lds[0]
            return [kb0, kb0 ^ 64], [
                vb0 if nb == 0 else vb0 ^ (32 * nb) for nb in range_constexpr(NB)
            ]

        mma_atom = fx.make_mma_atom(
            fx.rocdl.MFMA(16, 16, 32, fx.BFloat16)
        )  # v_mfma_f32_16x16x32_bf16
        if const_expr(USE_NATIVE_FP8_QK_PV):
            fp8_mma_atom = fx.make_mma_atom(
                fx.rocdl.cdna4.MFMA(16, 16, 32, fx.Float8E4M3FN)
            )  # v_mfma_f32_16x16x32_fp8_fp8
        if const_expr(USE_TWO_TERM_FP8_QK):
            # Takes the E8M0 scales as per-call [data, scale] operand groups,
            # which is what the two-term Q needs: K unit-scaled, Q carrying its
            # row's power of two.
            scale_mma_atom = fx.make_mma_atom(
                fx.rocdl.cdna4.MFMAScale(16, 16, 128, fx.Float8E4M3FN)
            )  # v_mfma_scale_f32_16x16x128_f8f6f4

        def frag(value, dtype):
            """A register fragment holding value, as fx.gemm takes its operands; the
            copy folds away."""
            t = fx.make_rmem_tensor(len(value), dtype)
            t.store(fx.Vector(value))
            return t

        def mma(acc, a, b):
            """acc + A B: BF16 operands of 8, or FP8 ones as one i64 each.

            The FP8 operands arrive packed as one i64 each and are reinterpreted
            as the atom's eight E4M3 elements; the bitcast carries no conversion.
            """
            if const_expr(USE_NATIVE_FP8_QK_PV):
                acc_frag = frag(acc, fx.Float32)

                def e4m3(word):
                    return fx.Vector.from_elements([word], dtype=fx.Int64).bitcast(
                        fx.Float8E4M3FN
                    )

                fx.gemm(
                    fp8_mma_atom,
                    acc_frag,
                    frag(e4m3(a), fx.Float8E4M3FN),
                    frag(e4m3(b), fx.Float8E4M3FN),
                    acc_frag,
                )
                return fx.Vector(acc_frag.load())
            acc_frag = frag(acc, fx.Float32)
            fx.gemm(
                mma_atom,
                acc_frag,
                frag(a, fx.BFloat16),
                frag(b, fx.BFloat16),
                acc_frag,
            )
            return fx.Vector(acc_frag.load())

        def widen(words):
            """The FP8 bytes of i32 ``words``, in order, as BF16.

            E4M3 is a subset of BF16's range and precision, so this is exact,
            and a unit scale keeps the scaled instruction exact too.

            The packed ROCDL op does this rather than a typed bitcast to
            ``Float8E4M3FN`` followed by ``Vector.to(BFloat16)``. On the
            FlyDSL this package pins, that bitcast leaves a
            ``builtin.unrealized_conversion_cast`` from ``vector<16xi8>``
            which has no LLVM translation, so the kernel fails to export.
            Revisit only against a FlyDSL that resolves that cast.
            """
            one = fx.Float32(1.0).ir_value()
            elems = []
            for w in words:
                for hi in (False, True):
                    pair = fx.Vector(
                        fx.rocdl.cvt_scalef32_pk_bf16_fp8(
                            T.vec(2, T.bf16), fx.Int32(w).ir_value(), one, hi
                        )
                    )
                    elems += [pair[0], pair[1]]
            return fx.Vector.from_elements(elems, dtype=fx.BFloat16)

        def widen_share(stage, slot, raw=None):
            """The shared slot: this lane's 16 FP8 bytes of stage's V tile, widened into 32
            BF16 bytes of BF16 V slot (visible to the other waves after the next
            barrier, behind an lgkmcnt(0)). raw: the bytes, read earlier."""
            if const_expr(raw is None):
                raw = widen_read(stage)
            wide = widen([raw[0], raw[1], raw[2], raw[3]]).bitcast(fx.Int64)
            for h in range_constexpr(2):
                fx.ptr_store(
                    fx.Vector.from_elements(
                        [wide[2 * h], wide[2 * h + 1]], dtype=fx.Int64
                    ),
                    fx.recast_iter(
                        shared_ptr(fx.Int64),
                        fx.add_offset(
                            lds,
                            fx.make_int_tuple(slot * VB_SLOT + wv_dst + h * 16),
                        ),
                    ),
                )

        def widen_read(stage):
            return fx.ptr_load(
                fx.recast_iter(
                    shared_ptr(fx.Int64),
                    fx.add_offset(lds, fx.make_int_tuple(stage * V_STRIDE + wv_src)),
                ),
                result_type=fx.Vector.make_type(2, fx.Int64),
            ).bitcast(fx.Int32)

        def qk_scores(stage, nrefs):
            """S = K Q^T for a stage: lane (g, l16) of chunk c holds token
            16c + 4g + i, row l16."""
            k_stage, _ = stage_bases(stage)
            s_acc = [[None] * CH for _ in range_constexpr(M)]

            def read_k(c):
                if const_expr(KV_IS_FP8):
                    return [
                        fx.ptr_load(
                            fx.recast_iter(
                                shared_ptr(fx.Int64),
                                fx.add_offset(
                                    lds, fx.make_int_tuple(k_stage[0] + k_imm[c][p])
                                ),
                            ),
                            result_type=fx.Vector.make_type(2, fx.Int64),
                        ).bitcast(fx.Int32)
                        for p in range_constexpr(KK // 2)
                    ]
                return [
                    fx.ptr_load(
                        fx.recast_iter(
                            shared_ptr(fx.Int64),
                            fx.add_offset(
                                lds, fx.make_int_tuple(k_stage[kk % 2] + k_imm[c][kk])
                            ),
                        ),
                        result_type=fx.Vector.make_type(2, fx.Int64),
                    ).bitcast(fx.BFloat16)
                    for kk in range_constexpr(KK)
                ]

            # Chunk c + 1's K reads issue under chunk c's MFMAs.
            k_ops = read_k(0)
            for c in range_constexpr(CH):
                k_next = read_k(c + 1) if c + 1 < CH else None
                for m in range_constexpr(M):
                    s_acc[m][c] = (
                        fx.full(4, fx.Float32(nrefs[m]), fx.Float32)
                        if const_expr(QK_ADDEND)
                        else fx.full(4, 0.0, fx.Float32)
                    )
                if const_expr(USE_TWO_TERM_FP8_QK):
                    # Windows of K words matching q_ops' hi/lo windows: 0-7, 4-11,
                    # then 8-11 with 0-3 (unit E8M0 scales).
                    w = [
                        k_ops[p][i]
                        for p in range_constexpr(3)
                        for i in range_constexpr(4)
                    ]
                    kwins = [w[0:8], w[4:12], w[8:12] + w[0:4]]
                    unit = frag(
                        fx.Vector.from_elements([fx.Int32(127)], dtype=fx.Int32),
                        fx.Int32,
                    )
                    for wi in range_constexpr(3):
                        a = frag(
                            fx.Vector.from_elements(kwins[wi], dtype=fx.Int32),
                            fx.Int32,
                        )
                        for m in range_constexpr(M):
                            q_scale_e8m0 = frag(
                                fx.Vector.from_elements([q_e8m0[m]], dtype=fx.Int32),
                                fx.Int32,
                            )
                            acc_frag = frag(s_acc[m][c], fx.Float32)
                            fx.gemm(
                                scale_mma_atom,
                                acc_frag,
                                [a, unit],
                                [frag(q_ops[m][wi], fx.Int32), q_scale_e8m0],
                                acc_frag,
                            )
                            s_acc[m][c] = fx.Vector(acc_frag.load())
                for kk in range_constexpr(0 if USE_TWO_TERM_FP8_QK else KK):
                    if const_expr(USE_NATIVE_FP8_QK_PV):
                        k_op = fx.Vector(k_ops[kk // 2]).bitcast(fx.Int64)[kk % 2]
                    else:
                        k_op = k_ops[kk]
                    for m in range_constexpr(M):
                        s_acc[m][c] = mma(s_acc[m][c], k_op, q_ops[m][kk])
                k_ops = k_next
            return [
                s_acc[m][c] for m in range_constexpr(M) for c in range_constexpr(CH)
            ]

        def online_softmax(it, s_flat, state, masked, loads):
            """Online softmax of one tile's scores: (state with O rescaled, P).
            loads: the DMA thunks to issue after the exp2 of each score index."""
            lane_tok = it * TILE + ts * SLOT_TOKENS + g * 4
            scores = []
            for m in range_constexpr(M):
                vals = []
                for c in range_constexpr(CH):
                    for i in range_constexpr(4):
                        v = fx.Float32(s_flat[m * CH + c][i])
                        if const_expr(masked):
                            rel = limit[m] - lane_tok
                            keep = fx.Int32(c * 16 + i) <= rel
                            v = keep.select(v, neg_inf)
                        vals.append(v)
                scores.append(vals)

            def exp_scores(nrefs, hk=None, adj=None):
                """P against the current reference, and each lane's tile sum per row.
                With QK_ADDEND the scores already hold the reference the QK
                started from; adj moves them to a new one."""
                p_ops = []
                tsum = []
                for m in range_constexpr(M):
                    p = []
                    for v in scores[m]:
                        if const_expr(QK_ADDEND):
                            arg = v if const_expr(adj is None) else v + adj[m]
                        else:
                            arg = fx.fma(v, qk_scales[m], nrefs[m])
                        e = fx.Float32(fx.exp2(arg, fastmath="fast"))
                        p.append(e)
                        if const_expr(hk is not None):
                            for load in hk.get(m * len(scores[m]) + len(p) - 1, []):
                                load()
                        if const_expr(len(p) % 8 == 0):
                            p8 = fx.Vector.from_elements(
                                p[len(p) - 8 :], dtype=fx.Float32
                            )
                            p_ops.append(
                                fp8_words(p8)
                                if const_expr(USE_NATIVE_FP8_QK_PV)
                                else p8.to(fx.BFloat16)
                            )
                    # Interleaved partial chains (NCH per dtype), then a tree.
                    parts = [p[k] for k in range_constexpr(NCH)]
                    for k in range_constexpr(NCH, len(p)):
                        parts[k % NCH] = parts[k % NCH] + p[k]
                    if const_expr(NCH == 4):
                        tsum.append((parts[0] + parts[1]) + (parts[2] + parts[3]))
                    else:
                        tsum.append(parts[0] + parts[1])
                return p_ops, tsum

            st = list(state)
            p_ops, tsum = exp_scores(st[:M], loads)
            # Each P <= its lane's tile sum: rescale only when a sum passes
            # 2**SUM_LOG2 (inf when a score overflows exp2 or the row has no
            # reference yet), so the row max is computed only then.
            over = tsum[0] > fx.Float32(SUM_LIMIT)
            for m in range_constexpr(1, M):
                over = over | (tsum[m] > fx.Float32(SUM_LIMIT))
            for m in range_constexpr(M):
                # Scores below -NREF_UNSET underflow exp2 instead of overflowing
                # it, so a row with no reference yet asks for the max pass on its
                # own account rather than through its tile sum.
                over = over | (fx.Float32(state[m]) == fx.Float32(NREF_UNSET))
            if any_lane(over):
                lmax = []
                for m in range_constexpr(M):
                    mx = scores[m][0]
                    for v in scores[m][1:]:
                        mx = fx.maxnumf(mx, v)
                    if const_expr(QK_ADDEND):
                        mx = mx - fx.Float32(state[m])
                    lmax.append(mx)
                st = rescale(st, lmax)
                if const_expr(QK_ADDEND):
                    p_ops, tsum = exp_scores(
                        st[:M],
                        adj=[
                            fx.Float32(st[m]) - fx.Float32(state[m])
                            for m in range_constexpr(M)
                        ],
                    )
                else:
                    p_ops, tsum = exp_scores(st[:M])
            for m in range_constexpr(M):
                st[M + m] = st[M + m] + tsum[m]
            return st, p_ops

        v_tr_atom = fx.make_copy_atom(
            fx.rocdl.cdna4.LDSReadTrans(16, 64), fx.BFloat16
        )  # ds_read_b64_tr_b16
        v_tr_layout = fx.make_layout(4, 1)
        v_tr8_atom = fx.make_copy_atom(
            fx.rocdl.cdna4.LDSReadTrans(8, 64), fx.Int8
        )  # ds_read_b64_tr_b8
        v_tr8_layout = fx.make_layout(8, 1)

        def read_v(stage, nb):
            """V block nb of every chunk, transposed: lane j holds dim j of tokens
            4g + k, k = 0..3."""
            parts = []
            if const_expr(USE_SHARED_BF16_V):
                # stage is the BF16 slot here.
                for c in range_constexpr(CH):
                    v_reg = fx.make_rmem_tensor(v_tr_layout, fx.BFloat16)
                    v_ptr = fx.recast_iter(
                        shared_ptr(fx.BFloat16),
                        fx.add_offset(
                            lds,
                            fx.make_int_tuple(
                                stage * VB_SLOT + v_lds_b[nb] + v_imm_b[c]
                            ),
                        ),
                    )
                    fx.copy(v_tr_atom, fx.make_view(v_ptr, v_tr_layout), v_reg)
                    parts.append(fx.Vector(v_reg.load()))
                return parts
            _, v_stage = stage_bases(stage)
            if const_expr(KV_IS_FP8):
                # One 8-token transpose read per chunk pair.
                for j in range_constexpr(CH // 2):
                    v_reg = fx.make_rmem_tensor(v_tr8_layout, fx.Int8)
                    v_ptr = fx.recast_iter(
                        shared_ptr(fx.Int8),
                        fx.add_offset(lds, fx.make_int_tuple(v_stage[nb] + v_imm[j])),
                    )
                    fx.copy(v_tr8_atom, fx.make_view(v_ptr, v_tr8_layout), v_reg)
                    parts.append(fx.Vector(v_reg.load()))
                return parts
            for c in range_constexpr(CH):
                v_reg = fx.make_rmem_tensor(v_tr_layout, fx.BFloat16)
                v_ptr = fx.recast_iter(
                    shared_ptr(fx.BFloat16),
                    fx.add_offset(lds, fx.make_int_tuple(v_stage[nb] + v_imm[c])),
                )
                fx.copy(v_tr_atom, fx.make_view(v_ptr, v_tr_layout), v_reg)
                parts.append(fx.Vector(v_reg.load()))
            return parts

        def pv_accumulate(stage, p_flat, st, v_first=None):
            """O += P V for a stage. v_first: block 0's V reads, issued earlier."""
            pairs = CH // 2
            o_acc = [
                [st[2 * M + m * NB + nb] for nb in range_constexpr(NB)]
                for m in range_constexpr(M)
            ]
            n_early = 0 if v_first is None else len(v_first)

            def v_block(b):
                return v_first[b] if b < n_early else read_v(stage, b)

            v_cur = v_block(0)
            for nb in range_constexpr(NB):
                parts = v_cur
                v_cur = v_block(nb + 1) if nb + 1 < NB else None
                if const_expr(USE_NATIVE_FP8_QK_PV):
                    v_ops = [fx.Vector(w).bitcast(fx.Int64)[0] for w in parts]
                # j outer: the two rows' MFMAs share a V operand and alternate
                # accumulators. BF16 and widening FP8 keep the m-outer order.
                if const_expr(USE_NATIVE_FP8_QK_PV):
                    order = [(j, m) for j in range(pairs) for m in range(M)]
                else:
                    order = [(j, m) for m in range(M) for j in range(pairs)]
                for j, m in order:
                    p_op = p_flat[m * pairs + j]
                    if const_expr(USE_NATIVE_FP8_QK_PV):
                        p_op = fx.Vector(p_op).bitcast(fx.Int64)[0]
                        v_op = v_ops[j]
                    else:
                        v_op = fx.Vector.from_elements(
                            [
                                parts[2 * j + c][i]
                                for c in range_constexpr(2)
                                for i in range_constexpr(4)
                            ],
                            dtype=fx.BFloat16,
                        )
                    o_acc[m][nb] = mma(o_acc[m][nb], v_op, p_op)
            return st[: 2 * M] + [
                o_acc[m][nb] for m in range_constexpr(M) for nb in range_constexpr(NB)
            ]

        def schedule_pv_qk():
            """One MFMA wave a SIMD: keep the PV and QK LDS reads LDS_READ_LEAD
            (FP8: LDS_READ_LEAD_FP8) MFMAs ahead."""
            if const_expr(USE_SHARED_BF16_V):
                n_ds = CH * KK // 2 + NB * CH
            elif const_expr(KV_IS_FP8):
                n_ds = CH * KK // 2 + NB * CH // 2
            else:
                n_ds = (NB + KK) * CH
            # The first EARLY_V blocks' V reads issue in the softmax phase.
            n_ds -= EV_BLOCKS * (CH // 2 if KV_IS_FP8 else CH)
            n_mfma = (
                M * NB * (CH // 2) + M * (KK // 2 if USE_TWO_TERM_FP8_QK else KK) * CH
            )
            lead = LDS_READ_LEAD_FP8 if KV_IS_FP8 else LDS_READ_LEAD
            fx.rocdl.sched_dsrd(lead)
            for _ in range_constexpr(n_ds - lead):
                fx.rocdl.sched_mfma(1)
                fx.rocdl.sched_dsrd(1)
            fx.rocdl.sched_mfma(n_mfma - (n_ds - lead))

        def smod(x):
            if const_expr(STAGES & (STAGES - 1) == 0):
                return x & (STAGES - 1)
            # x >= 0 (a tile offset from t_begin).
            return x - (x // STAGES) * STAGES

        def stagger_step(it, carry, masked, srel=None):
            """One tile of the pipeline: online_softmax of tile it (issuing a later
            tile's DMA), then pv_accumulate of tile it and qk_scores of tile it + 1.

            Group 1 runs one phase behind group 0: each phase X (softmax of tile i)
            pairs with the other group's phase Y (PV of tile i, QK of tile i + 1).
            Tile i + LEAD reuses tile i - 1's stage once group 1's PV of it ends; a
            group waits for its tile two slots before the first QK, when that tile is
            its only one in flight. srel: rel mod STAGES known at trace time, so the
            read stages are Python ints (the unrolled loop)."""
            rel = it - t_begin
            state = carry[:STATE]
            s_flat = carry[STATE : STATE + M * CH]
            pv_stage = smod(rel) if srel is None else srel % STAGES
            v_first = None
            if const_expr(EV_BLOCKS > 0):
                v_first = [read_v(pv_stage, b) for b in range_constexpr(EV_BLOCKS)]
                # Keep the reads here, ahead of the softmax (no sink to their use).
                sched_barrier()

            # Group 0's softmax runs beside group 1's PV of tile it - 1, so it fills
            # tile it - 2's stage.
            xt = it + (LEAD - 1) + grp
            loads = kv_tile_loads_lean(
                xt, smod(rel + (LEAD - 1) + grp), fx.Int32(carry[STATE + M * CH])
            )
            # Next step's table entry, read now and carried: no SMEM wait in either phase.
            phys_next = load_phys(xt + 1)
            at_score = {}
            for at, load in zip(dma_after_exp, loads):
                at_score.setdefault(at, []).append(load)
            if const_expr(USE_SHARED_BF16_V):
                # Shared widening in the softmax phase (beside the sibling's
                # MFMAs): group 0 widens tile it (landed by the last mid wait;
                # its slot's last reader, group 1's PV of it - 2, ended a phase
                # ago), group 1 widens tile it + 1 (landed by the barrier that
                # opened this phase; slot last read by group 1's PV of it - 1,
                # which ended then). Both before the mid barrier's lgkmcnt(0).
                w_rel = (rel if srel is None else fx.Int32(srel)) + grp
                w_stage = smod(w_rel)
                w_slot = w_rel & 1
                # After the last DMA thunk of that exp, so no DMA waits behind
                # it; the first softmax pass always runs.
                w_held = []
                at_score.setdefault(WIDEN_READ_AT_EXP, []).append(
                    lambda: w_held.append(widen_read(w_stage))
                )
            st, p_flat = online_softmax(it, s_flat, state, masked, at_score)
            if const_expr(USE_SHARED_BF16_V):
                # At the end of the softmax phase, so the store lands after the
                # last DMA has issued and before the mid barrier's lgkmcnt(0).
                widen_share(w_stage, w_slot, w_held[0])
            p_flat = [_pin(p) for p in p_flat]
            sums = _pin(fx.Vector.from_elements(st[M : 2 * M], dtype=fx.Float32))
            st = st[:M] + [sums[m] for m in range_constexpr(M)] + st[2 * M :]
            # Group 0: its share of tile it + 1 has landed (tile it + 2's, just
            # issued, may be in flight). Group 1 needs only the end-of-step wait;
            # this one (its tile it + 2 share, issued a step ago) is free and saves
            # the branch. The carried table read landed long ago; clearing it here
            # keeps the PV + QK phase's LDS waits graded (a pending SMEM read forces
            # lgkmcnt(0) at the first one).
            fx.rocdl.s_waitcnt(vmcnt=INF * TILE_LOADS, lgkmcnt=0)
            gpu.barrier()
            # The wave in its MFMA phase wins issue over the sibling's softmax.
            set_priority(1)
            if const_expr(USE_SHARED_BF16_V):
                pv_src = (rel & 1) if srel is None else srel % 2
            else:
                pv_src = pv_stage
            # The last tile's lookahead QK reads a stale stage; it is unused.
            state = pv_accumulate(pv_src, p_flat, st, v_first)
            s_next = qk_scores(
                smod(rel + 1) if srel is None else (srel + 1) % STAGES, state[:M]
            )
            schedule_pv_qk()
            set_priority(0)
            # Group 1: its share of tile it + 2 has landed (tile it + 3's, just
            # issued, may be in flight). Group 0 needs only the mid-step wait; this
            # one is free and saves the branch.
            fx.rocdl.s_waitcnt(vmcnt=INF * TILE_LOADS)
            if const_expr(srel is not None):
                # Unrolled steps share a block: keep the next step's DMA prep (SALU)
                # out of this MFMA phase's tail.
                sched_barrier()
            gpu.barrier()
            if const_expr(srel is not None):
                sched_barrier()
            return list(state) + list(s_next) + [phys_next]

        def epilogue(final):
            """Normalize O by l and store it: unsplit blocks as bf16 rows of out,
            split ones as FP32 partials with m and l."""
            m_fin = [
                # Equality, not an ordering: a reference set from the data can be
                # any finite value, including one past the sentinel's magnitude.
                (final[m] != fx.Float32(NREF_UNSET)).select(-final[m], neg_inf)
                for m in range_constexpr(M)
            ]
            l_fin = []
            for m in range_constexpr(M):
                lr = final[M + m]
                for sh in (16, 32):
                    lr = lr + fx.Float32(fx.gpu.shuffle_xor(lr, sh, WAVE))
                l_fin.append(lr)
            o_fin = [
                [final[2 * M + m * NB + nb] for nb in range_constexpr(NB)]
                for m in range_constexpr(M)
            ]

            partial = slot
            rinfo = fx.ptr_load(
                fx.add_offset(fx.recast_iter(fx.Int32, reduce_ptr), seq * 2),
                result_type=fx.Vector.make_type(2, fx.Int32),
            )
            split_row = uniform(fx.Int32(rinfo[1])) > 1

            # Per-partial resources: padded rows land past them and are dropped, and
            # the unused path's are empty.
            def part_bytes(n):
                return fx.Int64(split_row.select(fx.Int32(n), fx.Int32(0)))

            pout = ptr_buf_tensor(
                uniform64(buf_base_i64(pout_ptr) + fx.Int64(partial) * (ROWS * DV * 4)),
                fx.Float32,
                num_records_bytes=part_bytes(ROWS * DV * 4),
            )
            # The block's valid query rows of out; padded rows drop.
            row_bytes = GQA * DV * 2
            dout = ptr_buf_tensor(
                uniform64(
                    buf_base_i64(out_ptr) + fx.Int64(first_row) * fx.Int64(row_bytes)
                ),
                fx.BFloat16,
                num_records_bytes=fx.Int64(
                    uniform(split_row.select(fx.Int32(0), valid * row_bytes))
                ),
            )
            dout = fx.logical_divide(dout, fx.make_layout(1, 1))
            pmax = ptr_buf_tensor(
                uniform64(buf_base_i64(pmax_ptr) + fx.Int64(partial) * (ROWS * 4)),
                fx.Float32,
                num_records_bytes=part_bytes(ROWS * 4),
            )
            psum = ptr_buf_tensor(
                uniform64(buf_base_i64(psum_ptr) + fx.Int64(partial) * (ROWS * 4)),
                fx.Float32,
                num_records_bytes=part_bytes(ROWS * 4),
            )
            pout = fx.logical_divide(pout, fx.make_layout(1, 1))
            st_f32x4 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Float32)
            st_bf16x8 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)

            def store_output(fp32_part):
                for m in range_constexpr(M):
                    mm = m_fin[m]
                    safe = (mm > neg_inf).select(mm, zero)
                    w = fx.Float32(fx.exp2(mm - safe, fastmath="fast"))
                    lt = l_fin[m] * w
                    inv = (lt > zero).select(fx.Float32(_rcp(lt)), zero)
                    if const_expr(KV_IS_FP8):
                        inv = inv * v_scale
                    wb = fx.full(4, w * inv, fx.Float32)
                    row = queries[m] * GQA + l16
                    if const_expr(fp32_part):
                        for nb in range_constexpr(NB):
                            o32 = o_fin[m][nb] * wb
                            o_reg = fx.make_rmem_tensor(4, fx.Float32)
                            o_reg.store(o32)
                            fx.copy(
                                st_f32x4,
                                o_reg,
                                fx.slice(pout, (None, row * DV + nb * 16 + g * 4)),
                            )
                        pmax[row] = fx.Float32(mm * fx.Float32(1.0 / LOG2E))
                        psum[row] = fx.Float32(lt)
                    else:
                        # Row of query q, head h in out [tokens, GQA, DV].
                        drow = queries[m] * GQA + l16
                        # Pack each 16-column block to bf16 (2 dwords a lane), then one
                        # v_permlane16_swap per dword pair of blocks (2k, 2k + 1) gives
                        # every lane 8 adjacent columns, so each dwordx4 store writes 64
                        # contiguous bytes of each of its 16 rows (the stores are
                        # write-request bound).
                        packs = [
                            (o_fin[m][nb] * wb).to(fx.BFloat16).bitcast(fx.Int32)
                            for nb in range_constexpr(NB)
                        ]
                        col = (g % 2) * 16 + (g // 2) * 8
                        for k in range_constexpr(NB // 2):
                            xs, ys = [], []
                            for j in range_constexpr(2):
                                x, y = permlane16_swap(
                                    packs[2 * k][j], packs[2 * k + 1][j]
                                )
                                xs.append(x)
                                ys.append(y)
                            o_reg = fx.make_rmem_tensor(8, fx.BFloat16)
                            o_reg.store(
                                fx.Vector.from_elements(
                                    xs + ys, dtype=fx.Int32
                                ).bitcast(fx.BFloat16)
                            )
                            fx.copy(
                                st_bf16x8,
                                o_reg,
                                fx.slice(dout, (None, drow * DV + 32 * k + col)),
                            )

            if split_row:
                store_output(True)
            else:
                store_output(False)

        def idle_wave_loads():
            """A wave whose queries are all padding issues only its DMA share of every
            tile, at the active waves' barriers."""
            if grp == 0:
                fx.rocdl.s_waitcnt(vmcnt=INF * TILE_LOADS)
            else:
                fx.rocdl.s_waitcnt(vmcnt=(INF + 1) * TILE_LOADS)
            gpu.barrier()
            if grp == 1:
                if const_expr(USE_SHARED_BF16_V):
                    widen_share(0, 0)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                gpu.barrier()
            if grp == 1:
                fx.rocdl.s_waitcnt(vmcnt=INF * TILE_LOADS)
            gpu.barrier()
            for tile_i in range(t_begin, t_end, 1):
                it_i = fx.Int32(tile_i)
                rel_i = it_i - t_begin
                xt_i = it_i + (LEAD - 1) + grp
                for load in kv_tile_loads(
                    xt_i, smod(rel_i + (LEAD - 1) + grp), xt_i < t_end
                ):
                    load()
                if const_expr(USE_SHARED_BF16_V):
                    # As stagger_step: in the softmax-phase interval, group 0
                    # widens tile i, group 1 tile i + 1.
                    widen_share(smod(rel_i + grp), (rel_i + grp) & 1)
                    fx.rocdl.s_waitcnt(vmcnt=INF * TILE_LOADS, lgkmcnt=0)
                else:
                    fx.rocdl.s_waitcnt(vmcnt=INF * TILE_LOADS)
                gpu.barrier()
                fx.rocdl.s_waitcnt(vmcnt=INF * TILE_LOADS)
                gpu.barrier()
            if grp == 0:
                gpu.barrier()
            fx.rocdl.s_waitcnt(vmcnt=0)
            gpu.barrier()

        # Waves whose queries are all padding (decode blocks have one valid query, so
        # waves 1-7) skip QK, softmax, PV and the stores; they still issue their DMA
        # share of every tile and keep the active waves' barrier count and placement,
        # so the shared K/V ring stays correct.
        active = queries[0] < valid
        if active:
            # Prologue: tile 0 ready for group 0's QK, then group 1 falls one phase
            # behind. Tiles 0-1 (group 0) or 0-2 (group 1) in flight: tile 0 lands
            # first.
            if grp == 0:
                fx.rocdl.s_waitcnt(vmcnt=INF * TILE_LOADS)
            else:
                fx.rocdl.s_waitcnt(vmcnt=(INF + 1) * TILE_LOADS)
            gpu.barrier()
            if grp == 1:
                if const_expr(USE_SHARED_BF16_V):
                    # Group 1's share of tile 0 into BF16 slot 0 (group 0 widens
                    # its share in the first softmax phase), visible after the
                    # next barrier; group 0 goes straight to its QK.
                    widen_share(0, 0)
                    fx.rocdl.s_waitcnt(lgkmcnt=0)
                gpu.barrier()
            s0 = qk_scores(0, [fx.Float32(NREF_UNSET)] * M)
            if grp == 1:
                fx.rocdl.s_waitcnt(vmcnt=INF * TILE_LOADS)
            gpu.barrier()
            carry = list(init) + list(s0)
            carry.append(load_phys(fx.Int32(t_begin + (LEAD - 1) + grp)))
            # Loops on i32 bounds: a scalar compare (an index induction variable
            # lowers to a 64-bit VALU compare). The unmasked loop runs 4 tiles per
            # iteration on compile-time stages 0-3 (rel is a multiple of 4 at each
            # iteration start), then a dynamic remainder loop of < 4 tiles.
            if const_expr(STAGES == 4):
                t_four = t_begin + ((t_split - t_begin) & ~3)
            else:
                t_four = t_begin + ((t_split - t_begin) // STAGES) * STAGES
            for tile_i in range(t_begin, t_four, STAGES):
                for s4 in range_constexpr(STAGES):
                    carry = stagger_step(fx.Int32(tile_i) + s4, carry, False, s4)
            for tile_i in range(t_four, t_split, 1):
                carry = stagger_step(fx.Int32(tile_i), carry, False)
            for tile_i in range(t_split, t_end, 1):
                carry = stagger_step(fx.Int32(tile_i), carry, True)
            final = carry[:STATE]
            # Take the next task's ticket now: its atomic drains with the last
            # tiles' DMA under the vmcnt(0) below, instead of after the epilogue
            # stores. Wave 0 always has a valid query, so it is active.
            next_ticket = fx.Int32(0)
            if tid == 0:
                next_ticket = fx.Int32(
                    fx.atomic_add(
                        fx.recast_iter(fx.Int32, ticket_ptr),
                        fx.Int32(1),
                        syncscope=fx.rocdl.SyncScope.Agent,
                    )
                )
            if grp == 0:
                gpu.barrier()
            fx.rocdl.s_waitcnt(vmcnt=0)
            gpu.barrier()
            # No wave touches the ring after the barrier above.
            if tid == 0:
                fx.ptr_store(
                    fx.Vector.from_elements([next_ticket], dtype=fx.Int32),
                    fx.recast_iter(
                        shared_ptr(fx.Int32),
                        fx.add_offset(lds, fx.make_int_tuple(total_bytes - 4)),
                    ),
                )
            epilogue(final)
        else:
            idle_wave_loads()

        # No closing barrier: the persistent loop's ticket barrier follows, and no
        # LDS is touched since the post-loop barrier.

    @flyc.kernel(name=kernel_name, known_block_size=(NWAVES * WAVE, 1, 1))
    def pa_decode_pingpong_kernel(
        pmax_ptr: fx.Pointer,
        psum_ptr: fx.Pointer,
        pout_ptr: fx.Pointer,
        query_ptr: fx.Pointer,
        key_cache_ptr: fx.Pointer,
        value_cache_ptr: fx.Pointer,
        block_tables_ptr: fx.Pointer,
        max_blocks_per_seq: fx.Int32,
        stride_q_row: fx.Int32,
        stride_q_head: fx.Int32,
        work_info_ptr: fx.Pointer,
        work_capacity: fx.Int32,
        query_map_ptr: fx.Pointer,
        out_ptr: fx.Pointer,
        reduce_ptr: fx.Pointer,
        ticket_ptr: fx.Pointer,
        n_ctas: fx.Int32,
        k_scale_ptr: fx.Pointer,
        v_scale_ptr: fx.Pointer,
    ):
        if const_expr(KV_IS_FP8):

            def device_scalar(ptr):
                bits = fx.rocdl.s_buffer_load(
                    fx.get_iter(ptr_buf_tensor(ptr, fx.Int32)), fx.Int32(0)
                )
                return fx.Vector.from_elements(
                    [fx.Int32(bits)], dtype=fx.Int32
                ).bitcast(fx.Float32)[0]

            k_scaled = fx.Float32(scale_log2) * device_scalar(k_scale_ptr)
            v_scale = device_scalar(v_scale_ptr)
        else:
            k_scaled = fx.Float32(scale_log2)
            v_scale = fx.Float32(1.0)
        # Persistent CTAs: CTA b runs task b, then takes tickets (an atomic counter
        # zeroed by the plan) for tasks n_ctas, n_ctas + 1, ..., so
        # tasks still start in plan order (longest first) on whichever CTA frees up
        # first. The ticket reaches the other waves through the last LDS word of
        # the allocation. On BF16 that word is the ring's last, so the next
        # task's DMA overwrites it and the prologue barriers order that write
        # after the ticket reads. FP8 places the word past the ring and the DMA
        # scratch, where nothing overwrites it.
        # The LDS ring's byte base: an ir.Value pointer, which scf control flow can
        # carry (SharedStorage cannot).
        lds = fx.recast_iter(
            fx.Uint8, fx.SharedAllocator().allocate(SharedStorage).peek().buf.ptr
        )
        lds_word = fx.recast_iter(
            shared_ptr(fx.Int32), fx.add_offset(lds, fx.make_int_tuple(total_bytes - 4))
        )
        work = fx.recast_iter(fx.Int32, work_info_ptr)
        tick = fx.recast_iter(fx.Int32, ticket_ptr)
        # A kernel argument rather than grid_dim, which calls __ockl_get_num_groups (a
        # real call, here inside the task loop, that pins registers across it).
        n_ctas = uniform(n_ctas)
        tid0 = fx.Int32(fx.thread_idx.x) == 0
        slot = uniform(fx.block_idx.x)
        while slot < work_capacity:
            task = fx.ptr_load(
                fx.add_offset(work, slot * 4),
                result_type=fx.Vector.make_type(4, fx.Int32),
            )
            start = fx.Int32(task[1])
            end = fx.Int32(task[2])
            if start < end:
                _task(
                    lds,
                    pmax_ptr,
                    psum_ptr,
                    pout_ptr,
                    query_ptr,
                    key_cache_ptr,
                    value_cache_ptr,
                    block_tables_ptr,
                    query_map_ptr,
                    max_blocks_per_seq,
                    stride_q_row,
                    stride_q_head,
                    fx.Int32(task[0]),
                    start,
                    end,
                    fx.Int32(task[3]),
                    slot,
                    out_ptr,
                    reduce_ptr,
                    ticket_ptr,
                    k_scaled,
                    v_scale,
                )
            # A task takes its ticket before its epilogue; an empty one here.
            if start >= end:  # noqa: SIM102 -- nested scf.if; `and` would need __bool__
                if tid0:
                    t = fx.atomic_add(
                        tick, fx.Int32(1), syncscope=fx.rocdl.SyncScope.Agent
                    )
                    fx.ptr_store(
                        fx.Vector.from_elements([fx.Int32(t)], dtype=fx.Int32),
                        lds_word,
                    )
            gpu.barrier()
            nxt = fx.ptr_load(lds_word, result_type=fx.Vector.make_type(1, fx.Int32))
            slot = uniform(fx.Int32(nxt[0]) + n_ctas)
            # Every wave has read the ticket before tid 0 can write the next one.
            gpu.barrier()

    @flyc.jit
    def pa_decode_pingpong_launch(
        pmax: fx.Pointer,
        psum: fx.Pointer,
        pout: fx.Pointer,
        query: fx.Pointer,
        key_cache: fx.Pointer,
        value_cache: fx.Pointer,
        block_tables: fx.Pointer,
        out: fx.Pointer,
        max_blocks_per_seq: fx.Int32,
        stride_q_row: fx.Int32,
        stride_q_head: fx.Int32,
        work_info: fx.Pointer,
        work_capacity: fx.Int32,
        query_map: fx.Pointer,
        reduce_info: fx.Pointer,
        ticket: fx.Pointer,
        n_ctas: fx.Int32,
        k_scale: fx.Pointer,
        v_scale: fx.Pointer,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        pa_decode_pingpong_kernel(
            pmax,
            psum,
            pout,
            query,
            key_cache,
            value_cache,
            block_tables,
            max_blocks_per_seq,
            stride_q_row,
            stride_q_head,
            work_info,
            work_capacity,
            query_map,
            out,
            reduce_info,
            ticket,
            n_ctas,
            k_scale,
            v_scale,
            # Packed FP32 softmax VALU stalls behind the sibling wave's MFMAs and
            # added 40-47 SGPR spills.
            value_attrs=no_packed_fp32_attrs(),
        ).launch(grid=(n_ctas, 1, 1), block=(NWAVES * WAVE, 1, 1), stream=stream)

    pa_decode_pingpong_launch.compile_hints.update(waves_per_eu=2, fastmath="contract")
    # iterative-ilp re-schedules for latency.
    llvm_options = {"amdgpu-sched-strategy": "iterative-ilp"}
    if kv_dtype == "fp8":
        # SLP off: packed f32 does not issue beside the sibling wave's MFMAs.
        # Only on the FP8 path: it costs the BF16 path about a tenth of its time.
        llvm_options["slp-threshold"] = 100000
    pa_decode_pingpong_launch.compile_hints["llvm_options"] = llvm_options
    return pa_decode_pingpong_launch


# --- plan -----------------------------------------------------------------------


@aot_factory("unified_attention_varlen_plan")
@cache
def compile_plan(max_batch, threads):
    """One task per live block, except the last TAIL_ROWS live blocks at or past row
    ``tail_floor``, which get up to ``max_parts`` tasks each.

    Batch, task capacity and partition cap are runtime values. Blocks arrive sorted
    longest first, so live blocks are a prefix. Per CTA: count_tiles, a reduction,
    split_tasks, a scan, record_rows, write_work.
    """
    scan_counts = fx.coop.BlockScan[fx.Int32, threads]
    reduce_rows = fx.coop.BlockReduce[fx.Int32, threads]

    @fx.struct
    class TaskStorage:
        ends: fx.Array[fx.Int32, max_batch, 16]

    def visible_tiles(ctx):
        """KV_COMPUTE_BLOCK-token plan tiles of a context."""
        return (
            fx.max(fx.Int64(ctx), fx.Int64(0)) + (KV_COMPUTE_BLOCK - 1)
        ) // KV_COMPUTE_BLOCK

    # Lookup reaches rows below max_batch, so it needs one fewer level than
    # max_batch.bit_length() at power-of-two buckets.
    lookup_bits = (max_batch - 1).bit_length()

    @flyc.kernel(
        name=f"pa_decode_plan_tail_kernel_b{max_batch}_t{threads}",
        known_block_size=[threads, 1, 1],
    )
    def pa_decode_plan_kernel(
        lengths_ptr: fx.Pointer,
        work_ptr: fx.Pointer,
        reduce_ptr: fx.Pointer,
        batch: fx.Int32,
        capacity: fx.Int32,
        max_parts: fx.Int32,
        tail_floor: fx.Int32,
        ticket_ptr: fx.Pointer,
        num_tickets: fx.Int32,
    ):
        tid = fx.thread_idx.x
        lengths = ptr_buf_tensor(lengths_ptr)
        work = ptr_buf_tensor(work_ptr)
        reduce_info = ptr_buf_tensor(reduce_ptr)
        # Zero the tile kernel's ticket counters (it runs after this kernel on the
        # same stream), so the host need not launch a memset.
        tickets = ptr_buf_tensor(ticket_ptr)
        for t in range(tid, num_tickets, threads):
            tickets[t] = fx.Int32(0)
        smem = fx.SharedAllocator()
        count_storage = smem.allocate(scan_counts.SharedStorage).peek()
        row_storage = smem.allocate(reduce_rows.SharedStorage).peek()
        task_ends = smem.allocate(TaskStorage).peek().ends
        # Each thread owns consecutive rows, so scans of per-thread totals preserve
        # sequence order. Buckets that fit the block give each thread at most one
        # row; larger ones walk rows with runtime bounds, so padding rows cost
        # nothing and register use does not grow with the bucket.
        single = max_batch <= threads

        def count_tiles():
            """The thread's (KV tiles, rows with any tile)."""
            if fx.const_expr(single):
                row_ctx = fx.Int32(0)
                if row < batch:
                    row_ctx = lengths[row]
                thread_tiles = visible_tiles(row_ctx)
                thread_rows = fx.Int32(thread_tiles > 0)
            else:
                thread_tiles = fx.Int64(0)
                thread_rows = fx.Int32(0)
                for seq in range(row_begin, row_end):
                    tiles = visible_tiles(lengths[seq])
                    thread_tiles = thread_tiles + tiles
                    thread_rows = thread_rows + fx.Int32(tiles > 0)
            return thread_tiles, thread_rows

        def split(tiles, row):
            """A row's task count: tail rows get one task per TAIL_MIN_PIECE tiles."""
            return (tiles > 0).select(
                (row >= tail_lo).select(
                    fx.Int32(
                        fx.max(
                            fx.min(tiles // TAIL_MIN_PIECE, fx.Int64(max_parts)),
                            fx.Int64(1),
                        )
                    ),
                    fx.Int32(1),
                ),
                fx.Int32(0),
            )

        def split_tasks(task_ends, thread_tiles):
            """The thread's task count, each row's in task_ends."""
            if fx.const_expr(single):
                thread_tasks = fx.Int32(0)
                if thread_tiles > 0:
                    thread_tasks = split(thread_tiles, row)
            else:
                thread_tasks = fx.Int32(0)
                for seq in range(row_begin, row_end):
                    count = split(visible_tiles(lengths[seq]), seq)
                    task_ends[seq] = count
                    thread_tasks = thread_tasks + count
            return thread_tasks

        def record_rows(reduce_info, task_ends, row_start, thread_tasks):
            """Each row's first task and task count in reduce_info, and its task end in task_ends."""
            if fx.const_expr(single):
                if row < batch:
                    reduce_info[row * 2] = row_start
                    reduce_info[row * 2 + 1] = thread_tasks
                    task_ends[row] = row_start + thread_tasks
            else:
                # Rows are thread-private here; convert counts to ends in place.
                for seq in range(row_begin, row_end):
                    count = task_ends[seq]
                    reduce_info[seq * 2] = row_start
                    reduce_info[seq * 2 + 1] = count
                    row_start = row_start + count
                    task_ends[seq] = row_start

        def write_work(work, total_tasks):
            """One work_info record (sequence, first tile, end tile, context) per slot;
            padding slots get zeros."""
            # Upper-bound search skips repeated ends from empty rows.
            for slot in range(tid, capacity, threads):
                if slot < total_tasks:
                    seq = fx.Int32(-1)
                    for bit in fx.range_constexpr(lookup_bits - 1, -1, -1):
                        candidate = seq + (1 << bit)
                        if candidate < batch:  # noqa: SIM102 -- guard the LDS read
                            if task_ends[candidate] <= slot:
                                seq = candidate
                    seq = seq + 1
                    start = fx.Int32(0)
                    if seq > 0:
                        start = task_ends[seq - 1]
                    count = task_ends[seq] - start
                    ctx = lengths[seq]
                    num_tiles = visible_tiles(ctx)
                    part = fx.Int64(slot - start)
                    work[slot * 4] = seq
                    work[slot * 4 + 1] = fx.Int32(part * num_tiles // count)
                    work[slot * 4 + 2] = fx.Int32((part + 1) * num_tiles // count)
                    work[slot * 4 + 3] = ctx
                else:
                    for field in fx.range_constexpr(4):
                        work[slot * 4 + field] = fx.Int32(0)

        if fx.const_expr(single):
            row = fx.Int32(tid)
        else:
            rows = (batch + threads - 1) // threads
            row_begin = fx.min(fx.Int32(tid) * rows, batch)
            row_end = fx.min(row_begin + rows, batch)
        thread_tiles, thread_rows = count_tiles()
        live_rows = reduce_rows(thread_rows, fx.ReductionOp.ADD, storage=row_storage)
        tail_lo = fx.max(live_rows - fx.Int32(TAIL_ROWS), tail_floor)
        thread_tasks = split_tasks(task_ends, thread_tiles)
        row_start, total_tasks = scan_counts.exclusive_with_aggregate(
            thread_tasks, fx.ReductionOp.ADD, storage=count_storage
        )
        # Captured tensors written under a runtime branch would become branch state:
        # pass them in.
        record_rows(reduce_info, task_ends, row_start, thread_tasks)
        fx.gpu.barrier()
        write_work(work, total_tasks)

    @flyc.jit
    def launch(
        lengths: fx.Pointer,
        work: fx.Pointer,
        reduce_info: fx.Pointer,
        batch: fx.Int32,
        capacity: fx.Int32,
        max_parts: fx.Int32,
        tail_floor: fx.Int32,
        ticket: fx.Pointer,
        num_tickets: fx.Int32,
        stream: fx.Stream,
    ):
        pa_decode_plan_kernel(
            lengths,
            work,
            reduce_info,
            batch,
            capacity,
            max_parts,
            tail_floor,
            ticket,
            num_tickets,
        ).launch(grid=(1, 1, 1), block=(threads, 1, 1), stream=stream)

    return launch


# --- tail reducer ---------------------------------------------------------------


@aot_factory("unified_attention_varlen_tail_reduce")
@cache
def compile_tail_reduce():
    """Merge the FP32 partials of each split block into its bf16 rows of out.

    One 64-thread CTA per (block, row); lane p owns partition p's
    statistics, and each lane reduces two adjacent output columns. Blocks with one
    task were stored by the tile kernel and are skipped.
    """
    parts, elems = TAIL_SPLIT, 2
    threads = _VALUE_DIM // elems
    assert threads == WAVE and parts <= WAVE
    offsets = tuple(
        o for o in (32, 16, 8, 4, 2, 1) if o < 1 << (parts - 1).bit_length()
    )

    @flyc.kernel(
        name=f"pa_decode_reduce_tail_kernel_obf16_d{_VALUE_DIM}_np{parts}_gqa{_GQA}",
        known_block_size=[threads, 1, 1],
    )
    def tail_reduce_kernel(
        output_ptr: fx.Pointer,
        exp_sums_ptr: fx.Pointer,
        max_logits_ptr: fx.Pointer,
        logits_ptr: fx.Pointer,
        stride_output_len: fx.Int32,
        stride_output_group_size: fx.Int32,
        stride_exp_sums_part: fx.Int32,
        stride_logits_part: fx.Int32,
        stride_logits_group: fx.Int32,
        reduce_info_ptr: fx.Pointer,
        query_map_ptr: fx.Pointer,
    ):
        batch_idx = fx.block_idx.x
        row_idx = fx.block_idx.y
        unit = fx.thread_idx.x
        exp_sums = fx.recast_iter(fx.Float32, exp_sums_ptr)
        max_logits = fx.recast_iter(fx.Float32, max_logits_ptr)
        reduce_info = fx.recast_iter(fx.Int32, reduce_info_ptr)

        zero_f = fx.Float32(0.0)
        neg_inf = fx.Float32(float("-inf"))
        lane = unit & fx.Int32(WAVE - 1)
        group_idx = row_idx & fx.Int32(_GQA - 1)
        query_idx = row_idx >> fx.Int32(_GQA.bit_length() - 1)
        qmap = fx.recast_iter(fx.Int32, query_map_ptr)
        first_row = fx.Int32(qmap[batch_idx * 4])
        valid_rows = fx.Int32(qmap[batch_idx * 4 + 2])
        row_elem = (
            first_row + query_idx
        ) * stride_output_len + group_idx * stride_output_group_size
        first_part = fx.Int32(reduce_info[batch_idx * 2])
        part_count = fx.Int32(reduce_info[batch_idx * 2 + 1])
        # Padded query rows get an empty resource: their stores are dropped.
        store_row = (query_idx < valid_rows) & (part_count > fx.Int32(1))
        output = ptr_buf_tensor(
            buf_base_i64(output_ptr) + fx.Int64(row_elem) * 2,
            fx.BFloat16,
            unit_elems=elems,
            num_records_bytes=fx.Int64(
                store_row.select(fx.Int32(_VALUE_DIM * 2), fx.Int32(0))
            ),
        )
        # Rebase in i64 before narrowing: the partials can exceed 2 GiB. The bound
        # zero-fills partitions past the live count.
        logits = ptr_buf_tensor(
            buf_base_i64(logits_ptr)
            + fx.Int64(first_part) * fx.Int64(stride_logits_part) * 4,
            fx.Float32,
            unit_elems=elems,
            unit_stride=1,
            num_records_bytes=fx.Int64(part_count) * fx.Int64(stride_logits_part) * 4,
        )
        load_atom = fx.make_copy_atom(fx.rocdl.BufferCopy64b(0), fx.Float32)
        store_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.BFloat16)

        if part_count > fx.Int32(1):
            live = lane < part_count
            offset = (
                first_part * stride_exp_sums_part
                + live.select(lane, fx.Int32(0)) * stride_exp_sums_part
                + row_idx
            )
            part_sum = live.select(fx.Float32(exp_sums[offset]), zero_f)
            part_max = live.select(fx.Float32(max_logits[offset]), neg_inf)
            values = []
            for part in fx.range_constexpr(parts):
                index = (
                    fx.Int32(part) * stride_logits_part
                    + row_idx * stride_logits_group
                    + unit * fx.Int32(elems)
                )
                fragment = fx.make_rmem_tensor(elems, fx.Float32)
                fx.copy(load_atom, fx.slice(logits, (index, None)), fragment)
                values.append(fx.Vector(fragment.load()))
            lane_max = part_max
            for o in offsets:
                lane_max = fx.max(
                    lane_max, fx.Float32(fx.gpu.shuffle_xor(lane_max, o, WAVE))
                )
            safe_max = (lane_max > neg_inf).select(lane_max, zero_f)
            scale = (part_max > neg_inf).select(
                fx.exp2((part_max - safe_max) * fx.Float32(LOG2E), fastmath="fast"),
                zero_f,
            )
            weight = part_sum * scale
            exp_sum = weight
            for o in offsets:
                with fx.arith.fastmath("fast"):
                    exp_sum = exp_sum + fx.Float32(fx.gpu.shuffle_xor(exp_sum, o, WAVE))
            weight = weight * fx.Float32(
                _rcp((exp_sum > zero_f).select(exp_sum, fx.Float32(1.0)))
            )
            acc = fx.full(2, 0.0, fx.Float32)
            for part in fx.range_constexpr(parts):
                # Increasing-part order and separate multiply/add rounding.
                acc = acc + values[part] * fx.gpu.shuffle_idx(weight, part, WAVE)
            fragment = fx.make_rmem_tensor(elems, fx.BFloat16)
            fragment.store(acc.to(fx.BFloat16))
            fx.copy(store_atom, fragment, fx.slice(output, (unit, None)))

    @flyc.jit
    def launch(
        output: fx.Pointer,
        exp_sums: fx.Pointer,
        max_logits: fx.Pointer,
        logits: fx.Pointer,
        stride_output_len: fx.Int32,
        stride_output_group_size: fx.Int32,
        stride_exp_sums_part: fx.Int32,
        stride_logits_part: fx.Int32,
        stride_logits_group: fx.Int32,
        blocks: fx.Int32,
        reduce_info: fx.Pointer,
        query_map: fx.Pointer,
        stream: fx.Stream,
    ):
        tail_reduce_kernel(
            output,
            exp_sums,
            max_logits,
            logits,
            stride_output_len,
            stride_output_group_size,
            stride_exp_sums_part,
            stride_logits_part,
            stride_logits_group,
            reduce_info,
            query_map,
        ).launch(
            grid=(blocks, _QUERY_BLOCK * _GQA, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    return launch


# --- host -----------------------------------------------------------------------


def workspace_requirements(num_tokens: int, num_seqs: int, num_cu: int):
    """Managed-buffer requirements of a call, from host-visible shapes only, so the
    router can reserve them before launch: ``(need, blocks, capacity, tail_lo)``.

    ``None`` means a capacity estimate below the 1-per-CU task budget (too small
    to fill the machine once, where the generic kernel's block splitting wins) or
    above what the planner's LDS holds: not this specialization.

    The estimate is a capacity heuristic, not a live-block count: it is an upper
    bound on live query blocks, loose by up to one block per sequence, and
    nothing here reads a length back from the device to tighten it. Padding rows
    therefore carry a batch over the budget on less work than the budget implies
    (240 metadata rows holding 249 query tokens between them estimate 256 with
    16 blocks live), and such a batch is slower here than on the generic kernel.
    It is still the better of the two host bounds available: it folds in the
    sequence count, which is what separates blocks spread over many sequences
    from the same number of blocks in one, and ``ceil(tokens / _QUERY_BLOCK)``
    alone does not.
    """
    pseudo = _pseudo_capacity(num_tokens, num_seqs, _QUERY_BLOCK)
    if pseudo < num_cu or pseudo > _MAX_PSEUDO_SEQS:
        return None
    # Live blocks are a prefix of at least pseudo - num_seqs rows, so the last
    # `tail` of them sit at or past tail_lo.
    tail = min(TAIL_ROWS, pseudo)
    tail_lo = max(0, pseudo - num_seqs - tail)
    capacity = pseudo + tail * (TAIL_SPLIT - 1)
    rows = _QUERY_BLOCK * _GQA
    slot_elems = rows * _VALUE_DIM
    need = {
        "query_map": (pseudo * 4, torch.int32),
        "context_lengths": (pseudo, torch.int32),
        "work_info": (capacity * 4, torch.int32),
        "reduce_info": (pseudo * 2, torch.int32),
        "ticket": (1, torch.int32),
        "tail_max_logits": (capacity * rows, torch.float32),
        "tail_exp_sums": (capacity * rows, torch.float32),
        # Only slots at or past tail_lo can belong to a split block; the tile kernel
        # takes a base shifted back tail_lo slots.
        "tail_output": ((capacity - tail_lo) * slot_elems, torch.float32),
    }
    return need, pseudo, capacity, tail_lo


def run(
    q,
    out,
    cu_seqlens_q,
    seqused_k,
    block_table,
    softmax_scale,
    workspace,
    num_cu,
    spec,
    kv,
    page_size,
    fp8_mfma=False,
):
    """Launch the specialization on caller-owned, graph-stable workspace.

    ``spec`` is this call's non-None ``workspace_requirements`` and ``page_size``
    the page the router validated; between them and ``kv`` the K and V tensors
    themselves are not needed here. ``kv`` is the router's ``_KVLaunch``: the
    compile-time KV dtype and the four device operands. ``fp8_mfma`` (FP8 KV
    only) selects compile_tile_kernel's E4M3-MFMA variant.
    """
    if q.shape[1] != _GQA:
        raise RuntimeError("the optimized varlen kernel takes one KV head")
    need, pseudo, capacity, tail_lo = spec
    for name, (size, dtype) in need.items():
        tensor = workspace[name]
        if tensor.dtype != dtype or tensor.numel() < size:
            raise RuntimeError(f"invalid optimized varlen workspace buffer: {name}")

    rows = _QUERY_BLOCK * _GQA
    slot_elems = rows * _VALUE_DIM
    query_map = workspace["query_map"][: pseudo * 4].view(pseudo, 4)
    contexts = workspace["context_lengths"][:pseudo]
    work_info = workspace["work_info"][: capacity * 4].view(capacity, 4)
    reduce_info = workspace["reduce_info"][: pseudo * 2].view(pseudo, 2)
    ticket = workspace["ticket"][:1]
    pmax = workspace["tail_max_logits"][: capacity * rows]
    psum = workspace["tail_exp_sums"][: capacity * rows]
    pout = workspace["tail_output"][: (capacity - tail_lo) * slot_elems]
    pout_addr = pout.data_ptr() - tail_lo * slot_elems * 4

    stream = torch.cuda.current_stream(q.device)
    build_query_block_map(
        cu_seqlens_q,
        seqused_k,
        q.shape[0],
        _QUERY_BLOCK,
        query_map,
        contexts,
        longest_first=True,
    )
    assert (pseudo * 4 + 15) // 16 * 16 + _PLAN_SCAN_LDS_BYTES <= LDS_BYTES
    max_batch = min(
        (LDS_BYTES - _PLAN_SCAN_LDS_BYTES) // 16 * 4, 1 << (pseudo - 1).bit_length()
    )
    # Also zeroes ``ticket``; recorded in graph capture, so every replay starts the
    # persistent queue from the same state.
    _run_compiled(
        compile_plan.lazy(
            max_batch, max(64, min(1024, 1 << (capacity - 1).bit_length()))
        ),
        ptr_arg(contexts, fx.Int32),
        ptr_arg(work_info, fx.Int32),
        ptr_arg(reduce_info, fx.Int32),
        pseudo,
        capacity,
        TAIL_SPLIT,
        tail_lo,
        ptr_arg(ticket, fx.Int32),
        1,
        stream,
    )
    _run_compiled(
        compile_tile_kernel.lazy(
            page_size,
            float(softmax_scale),
            kv_dtype=kv.kv_dtype,
            fp8_mfma=fp8_mfma and kv.kv_dtype == "fp8",
        ),
        ptr_arg(pmax, fx.Float32),
        ptr_arg(psum, fx.Float32),
        flyc.from_c_void_p(fx.Float32, pout_addr),
        ptr_arg(q, fx.BFloat16),
        kv.k,
        kv.v,
        ptr_arg(block_table, fx.Int32),
        ptr_arg(out, fx.BFloat16),
        int(block_table.shape[1]),
        int(q.stride(0)),
        int(q.stride(1)),
        ptr_arg(work_info, fx.Int32),
        capacity,
        ptr_arg(query_map, fx.Int32),
        ptr_arg(reduce_info, fx.Int32),
        ptr_arg(ticket, fx.Int32),
        min(capacity, num_cu),
        kv.k_scale,
        kv.v_scale,
        stream,
    )
    # Rows of the split blocks (at or past tail_lo) in out.
    blocks = pseudo - tail_lo
    _run_compiled(
        compile_tail_reduce.lazy(),
        ptr_arg(out, fx.BFloat16),
        ptr_arg(psum, fx.Float32),
        ptr_arg(pmax, fx.Float32),
        flyc.from_c_void_p(fx.Float32, pout_addr),
        out.stride(0),
        out.stride(1),
        rows,
        slot_elems,
        _VALUE_DIM,
        blocks,
        ptr_arg(reduce_info[tail_lo:], fx.Int32),
        ptr_arg(query_map[tail_lo:], fx.Int32),
        stream,
    )
    return out
