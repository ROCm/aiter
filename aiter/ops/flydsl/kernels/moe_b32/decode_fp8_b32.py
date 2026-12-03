# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Decode kernels of the fp8 32x32-block MoE layer (gfx950, ``block_m`` 16, ``inter_dim <= 256``).

Stage 1 (``compile_decode_gemm1_fp8_b32``), gate/up and SiLU: one workgroup per (routed block, 8 gate + 8 up rows),
the two halves packed into one 16x16x32 bf16 MFMA, K split over four waves. W1 rows and, for a block of at most four
valid rows, the token rows are copied into a wave-private double-buffered LDS ring with 16-byte-per-lane LDS DMA
(XOR-swizzled), so no workgroup barrier is needed before the cross-wave reduction. Each fp8 code converts exactly to
bf16 (``v_cvt_scalef32_pk_bf16_fp8`` with scale 1.0); one MFMA step spans one 32-wide K block, so the block scale is
applied in fp32 after the MFMA. The intermediate is compact, ``[tokens * topk, inter_dim]`` by route, and the first
workgroups zero ``out``.

Stage 2 (``compile_decode_gemm2_fp8_b32``), down projection times the routed weight: each wave owns 32 output rows and
copies its 32 x ``inter_dim`` W2 slab into wave-private LDS; the swapped MFMA layout lets each lane add packed bf16x2
into ``out`` with buffer atomics.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as _rocdl
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.act import silu_mul_batch
from aiter.ops.flydsl.kernels.tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
)

from .utils import _cvt_pk_bf16_f32_se, _udiv, _umod

WAVE_SIZE = 64
NUM_XCDS = 8
BM = 16
#: Stage 1: gate (and up) rows per workgroup, K waves, LDS ring depth.
TILE_N = 8
K_WAVES = 4
STAGES = 2
#: Cache policy of the weight copies: sc1 nt. Each routed block's weights are read once per call.
WEIGHT_AUX = 18
#: Stage 2: waves per workgroup (32 output rows each) and the largest inter dim whose W2 slab fits LDS in one copy.
NUM_WAVES = 4
DECODE_MAX_INTER = 256


def _raw(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _i32_attr(v):
    return ir.IntegerAttr.get(ir.IntegerType.get_signless(32), int(v))


def _uni(v):
    return fx.Int32(rocdl.readfirstlane(T.i32, _raw(fx.Int32(v))))


def _uni64(v):
    v = fx.Int64(v)
    lo = _uni(fx.Int32(v & fx.Int64(0xFFFFFFFF)))
    hi = _uni(fx.Int32(v >> fx.Int64(32)))
    return (fx.Int64(hi) << fx.Int64(32)) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))


def _s_load_i32(addr_i64, idx_i32=None):
    base = _uni64(
        addr_i64
        if idx_i32 is None
        else addr_i64 + fx.Int64(_uni(idx_i32)) * fx.Int64(4)
    )
    ptr = fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), base)
    return _uni(fx.ptr_load(ptr, result_type=T.i32))


def _make_raw_rsrc(addr_i64, num_bytes_i64):
    return buffer_ops.create_buffer_resource_from_addr(
        _raw(_uni64(addr_i64)),
        num_records_bytes=_raw(fx.Int64(num_bytes_i64)),
    )


def _lds_llvm_ptr(addr_i32):
    return fx.to_llvm_ptr(
        fx.inttoptr(
            fx.PointerType.get(T.i8, fx.AddressSpace.Shared), fx.Int32(addr_i32)
        )
    )


def _lds_load_vec(addr_i32, elem_ty, vec_len, align):
    ptr = fx.inttoptr(
        fx.PointerType.get(elem_ty, fx.AddressSpace.Shared, align),
        fx.Int32(addr_i32),
    )
    return fx.ptr_load(ptr, result_type=T.vec(vec_len, elem_ty))


def _lds_store_vec(val, addr_i32, elem_ty, align):
    ptr = fx.inttoptr(
        fx.PointerType.get(elem_ty, fx.AddressSpace.Shared, align),
        fx.Int32(addr_i32),
    )
    fx.ptr_store(_raw(val), ptr)


def _fp8x8_to_bf16x8_exact(raw_v2i32):
    """8 packed fp8 (E4M3) codes to 8 bf16, exactly (every E4M3 value is a bf16 value)."""
    v2 = fx.Vector(raw_v2i32)
    w0 = _raw(fx.Int32(v2[0]))
    w1 = _raw(fx.Int32(v2[1]))
    one = _raw(fx.Float32(1.0))
    v2bf = T.vec(2, T.bf16)
    p0 = fx.Vector(_rocdl.cvt_scalef32_pk_bf16_fp8(v2bf, w0, one, False)).bitcast(
        fx.Int32
    )[0]
    p1 = fx.Vector(_rocdl.cvt_scalef32_pk_bf16_fp8(v2bf, w0, one, True)).bitcast(
        fx.Int32
    )[0]
    p2 = fx.Vector(_rocdl.cvt_scalef32_pk_bf16_fp8(v2bf, w1, one, False)).bitcast(
        fx.Int32
    )[0]
    p3 = fx.Vector(_rocdl.cvt_scalef32_pk_bf16_fp8(v2bf, w1, one, True)).bitcast(
        fx.Int32
    )[0]
    return fx.Vector.from_elements([p0, p1, p2, p3], fx.Int32).bitcast(fx.BFloat16)


def _pack_f32x4_to_bf16x2_pair(v0, v1, v2, v3):
    lo_i32 = fx.Int32(_cvt_pk_bf16_f32_se(v0, v1))
    hi_i32 = fx.Int32(_cvt_pk_bf16_f32_se(v2, v3))
    pk0 = fx.Vector.from_elements([lo_i32], fx.Int32).bitcast(fx.BFloat16)
    pk1 = fx.Vector.from_elements([hi_i32], fx.Int32).bitcast(fx.BFloat16)
    return pk0, pk1, lo_i32, hi_i32


def _pin_f32(v):
    """Empty inline asm: keeps the compiler from sinking FMAs across K steps."""
    return fx.Float32(
        llvm.inline_asm(T.f32, [_raw(v)], "", "=v,0", has_side_effects=True)
    )


def _pin_i32_sgpr(v):
    """Empty inline asm: keeps the compiler from sinking a scalar load past a branch."""
    return fx.Int32(
        llvm.inline_asm(T.i32, [_raw(fx.Int32(v))], "", "=s,0", has_side_effects=True)
    )


def _fma_acc4(acc, tmp_v4f32, scale_f32, *, pin=False):
    t = fx.Vector(tmp_v4f32)
    out = [fmath.fma(fx.Float32(t[i]), scale_f32, acc[i]) for i in range_constexpr(4)]
    if const_expr(pin):
        return [_pin_f32(out[i]) for i in range_constexpr(4)]
    return out


def _select4_from_sgprs(f03_list, idx_0_to_3):
    f01 = (idx_0_to_3 == fx.Int32(0)).select(f03_list[0], f03_list[1])
    f23 = (idx_0_to_3 == fx.Int32(2)).select(f03_list[2], f03_list[3])
    return (idx_0_to_3 < fx.Int32(2)).select(f01, f23)


def _xcd_remap(pid, bound):
    """Bijection on [0, bound) giving each XCD a contiguous range of tiles."""
    xq = _udiv(bound, NUM_XCDS)
    xr = _umod(bound, NUM_XCDS)
    xc = _umod(pid, NUM_XCDS)
    return xc * xq + fx.min(xc, xr) + _udiv(pid, NUM_XCDS)


@functools.cache
def compile_decode_gemm1_fp8_b32(*, K: int, INTER: int, TOPK: int):
    """Stage 1: ``inter[route] = silu(x W1_gate^T) * (x W1_up^T)``; also zeroes ``out``."""
    assert K % (K_WAVES * 128) == 0
    assert INTER % 32 == 0

    NUM_N_BLOCKS = INTER // TILE_N
    CHUNK_K = 128
    KS = K // K_WAVES
    CHUNKS = KS // CHUNK_K
    ST = min(STAGES, CHUNKS)
    BLOCK_THREADS = K_WAVES * WAVE_SIZE
    KB_TOTAL = K // 32
    KB_WAVE = KS // 32
    N_SC_ROWS = (2 * INTER) // 32
    EXPERT_W1_BYTES = 2 * INTER * K
    EXPERT_SC_ELEMS = N_SC_ROWS * KB_TOTAL
    SLAB_W1_BYTES = TILE_N * K

    W_DMAS = 2
    # One ring stage: 8 gate + 8 up rows x 128 fp8 codes, then 4 token rows x 128 bf16.
    STAGE_BYTES = W_DMAS * 1024 + 1024
    WAVE_RING_BYTES = ST * STAGE_BYTES
    REDUCE_BYTES = K_WAVES * 1024
    LDS_BYTES = max(K_WAVES * WAVE_RING_BYTES, REDUCE_BYTES)

    kname = f"decode_gemm1_fp8_b32_k{K}_i{INTER}_tk{TOPK}"

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, LDS_BYTES, 16]

    @flyc.kernel(name=kname, known_block_size=[BLOCK_THREADS, 1, 1])
    def decode_gemm1_kernel(
        arg_x: fx.Int64,
        arg_w1: fx.Int64,
        arg_w1_scale: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_stids: fx.Int64,
        i32_tokens: fx.Int32,
        i32_grid: fx.Int32,
        arg_inter: fx.Int64,
        arg_out: fx.Int64,
    ):
        lds_base = fx.Int32(
            fx.ptrtoint(fx.SharedAllocator().allocate(SharedStorage).peek().raw.ptr)
        )
        tid = fx.Int32(gpu.thread_id("x"))
        bx = _uni(fx.Int32(gpu.block_id("x")))
        lane = tid & fx.Int32(WAVE_SIZE - 1)
        wid = _uni(tid.shrui(fx.Int32(6)))

        cumsum0 = _s_load_i32(arg_cumsum)
        total_m_blocks = _uni(cumsum0.shrui(fx.Int32(4)))
        bound = _uni(total_m_blocks * fx.Int32(NUM_N_BLOCKS))

        if bx < bound:
            tile = _uni(_xcd_remap(bx, bound))
            m_block_idx = _uni(_udiv(tile, NUM_N_BLOCKS))
            n_block_idx = _uni(_umod(tile, NUM_N_BLOCKS))

            aux_b = _i32_attr(WEIGHT_AUX)
            aux0 = _i32_attr(0)
            sz16 = _raw(fx.Int32(16))
            i32_0 = _raw(fx.Int32(0))

            # Sorted rows 0-4 of the block in one scalar batch: rows 0-3 feed the <=4-row path, row 4 picks the path.
            # Pinned so the loads are not sunk past the branch.
            e = _s_load_i32(arg_eids, m_block_idx)
            st_blk_rsrc = _make_raw_rsrc(
                arg_stids + fx.Int64(m_block_idx) * fx.Int64(BM * 4),
                fx.Int64(BM * 4),
            )
            f03_v = fx.Vector(
                _rocdl.ptr_s_buffer_load(T.vec(4, T.i32), st_blk_rsrc, i32_0, aux=aux0)
            )
            f4 = fx.Int32(
                _rocdl.ptr_s_buffer_load(
                    T.i32, st_blk_rsrc, _raw(fx.Int32(16)), aux=aux0
                )
            )
            f03 = [_pin_i32_sgpr(fx.Int32(f03_v[i])) for i in range_constexpr(4)]
            has_gt4 = (f4 & fx.Int32(0x00FFFFFF)) < i32_tokens

            g_row0 = _uni(n_block_idx * fx.Int32(TILE_N))
            u_row0 = _uni(fx.Int32(INTER) + g_row0)

            w1_expert_base = arg_w1 + fx.Int64(e) * fx.Int64(EXPERT_W1_BYTES)
            w1_g_rsrc = _make_raw_rsrc(
                w1_expert_base + fx.Int64(g_row0) * fx.Int64(K),
                fx.Int64(SLAB_W1_BYTES),
            )
            w1_u_rsrc = _make_raw_rsrc(
                w1_expert_base + fx.Int64(u_row0) * fx.Int64(K),
                fx.Int64(SLAB_W1_BYTES),
            )

            g_sc_row = _uni(g_row0.shrui(fx.Int32(5)))
            u_sc_row = _uni(u_row0.shrui(fx.Int32(5)))
            k_wave_base = _uni(wid * fx.Int32(KS))
            kb_wave_base = _uni(wid * fx.Int32(KB_WAVE))
            sc_base_g = arg_w1_scale + (
                fx.Int64(e) * fx.Int64(EXPERT_SC_ELEMS)
                + fx.Int64(g_sc_row) * fx.Int64(KB_TOTAL)
                + fx.Int64(kb_wave_base)
            ) * fx.Int64(4)
            sc_base_u = arg_w1_scale + (
                fx.Int64(e) * fx.Int64(EXPERT_SC_ELEMS)
                + fx.Int64(u_sc_row) * fx.Int64(KB_TOTAL)
                + fx.Int64(kb_wave_base)
            ) * fx.Int64(4)
            sc_g_rsrc = _make_raw_rsrc(sc_base_g, fx.Int64(KB_WAVE * 4))
            sc_u_rsrc = _make_raw_rsrc(sc_base_u, fx.Int64(KB_WAVE * 4))

            dma_r = lane.shrui(fx.Int32(3))
            dma_c_phys = lane & fx.Int32(7)
            dma_c_log0 = dma_c_phys ^ dma_r
            dma_c_log1 = dma_c_log0 ^ fx.Int32(1)
            voff_w0 = dma_r * fx.Int32(K) + k_wave_base + (dma_c_log0 << fx.Int32(4))
            voff_w1 = dma_r * fx.Int32(K) + k_wave_base + (dma_c_log1 << fx.Int32(4))

            wave_lds = _uni(lds_base + wid * fx.Int32(WAVE_RING_BYTES))

            row_m = lane & fx.Int32(15)
            lg = lane.shrui(fx.Int32(4))
            is_gate_out = lane < fx.Int32(32)

            x_bytes_i32 = _uni(i32_tokens * fx.Int32(K * 2))
            x_rsrc = _make_raw_rsrc(arg_x, fx.Int64(x_bytes_i32))

            # W1 rows are XOR-swizzled in LDS so the 64 banks are conflict-free.
            rd_row = row_m
            rd_swz = (rd_row & fx.Int32(7)) ^ rd_row.shrui(fx.Int32(3))
            rd_sub8 = (lg & fx.Int32(1)) << fx.Int32(3)
            rd_lg_hi = lg.shrui(fx.Int32(1))
            rd_bases = [
                wave_lds
                + (rd_row << fx.Int32(7))
                + (((fx.Int32(s * 2) + rd_lg_hi) ^ rd_swz) << fx.Int32(4))
                + rd_sub8
                for s in range_constexpr(4)
            ]

            zero4 = fx.Vector.filled(4, 0.0, fx.Float32)
            v8bf = T.vec(8, T.bf16)
            v4f = T.vec(4, T.f32)

            def issue_w_dyn(j_i32, st_lds_i32):
                soff = _raw(_uni(j_i32 << fx.Int32(7)))
                _rocdl.raw_ptr_buffer_load_async_lds(
                    w1_g_rsrc,
                    _lds_llvm_ptr(st_lds_i32),
                    sz16,
                    _raw(voff_w0),
                    soff,
                    i32_0,
                    aux=aux_b,
                )
                _rocdl.raw_ptr_buffer_load_async_lds(
                    w1_u_rsrc,
                    _lds_llvm_ptr(st_lds_i32 + fx.Int32(1024)),
                    sz16,
                    _raw(voff_w1),
                    soff,
                    i32_0,
                    aux=aux_b,
                )

            issue_w_dyn(fx.Int32(0), wave_lds)

            row_m_c = fx.min(row_m, fx.Int32(3))
            # row_m_c and lg are in 0..3, so (s * 4 + lg) ^ row_m_c == s * 4 + (lg ^ row_m_c): one base register plus
            # an immediate offset per step.
            a_rd_base = (
                wave_lds
                + fx.Int32(W_DMAS * 1024)
                + (row_m_c << fx.Int32(8))
                + ((lg ^ row_m_c) << fx.Int32(4))
            )

            acc_out_r = [
                fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Float32)
                for _ in range_constexpr(4)
            ]
            fused_out_r = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)

            if not has_gt4:
                # At most four valid rows (a sorted block's valid rows come first): the token rows go through the
                # LDS ring as well.
                a_fused = _select4_from_sgprs(f03, lg)
                a_tok = a_fused & fx.Int32(0x00FFFFFF)
                a_valid = a_tok < i32_tokens
                a_voff_dma = a_valid.select(
                    a_tok * fx.Int32(K * 2)
                    + (k_wave_base << fx.Int32(1))
                    + ((row_m ^ lg) << fx.Int32(4)),
                    x_bytes_i32,
                )

                def issue_a_dyn(j_i32, st_lds_i32):
                    a_soff = _raw(_uni(j_i32 << fx.Int32(8)))
                    _rocdl.raw_ptr_buffer_load_async_lds(
                        x_rsrc,
                        _lds_llvm_ptr(st_lds_i32 + fx.Int32(W_DMAS * 1024)),
                        sz16,
                        _raw(a_voff_dma),
                        a_soff,
                        i32_0,
                        aux=aux0,
                    )

                def issue_wa_dyn(j_i32, st_lds_i32):
                    issue_w_dyn(j_i32, st_lds_i32)
                    issue_a_dyn(j_i32, st_lds_i32)

                issue_a_dyn(fx.Int32(0), wave_lds)
                for j in range_constexpr(1, ST):
                    issue_wa_dyn(
                        fx.Int32(j), _uni(wave_lds + fx.Int32(j * STAGE_BYTES))
                    )
                rocdl.sched_barrier(0)

                DMAS_TOT = W_DMAS + 1
                UNROLL_FAST = CHUNKS <= 6

                def compute_chunk_fast(b_data, a_raws, g_sc4, u_sc4, accs):
                    # Each FMA reads an MFMA result issued two steps earlier, past the MFMA-to-VALU latency.
                    b_use = [
                        _fp8x8_to_bf16x8_exact(b_data[s]) for s in range_constexpr(4)
                    ]
                    t0 = rocdl.mfma_f32_16x16x32_bf16(
                        T.f32x4, [_raw(b_use[0]), _raw(a_raws[0]), _raw(zero4), 0, 0, 0]
                    )
                    t1 = rocdl.mfma_f32_16x16x32_bf16(
                        T.f32x4, [_raw(b_use[1]), _raw(a_raws[1]), _raw(zero4), 0, 0, 0]
                    )
                    t2 = rocdl.mfma_f32_16x16x32_bf16(
                        T.f32x4, [_raw(b_use[2]), _raw(a_raws[2]), _raw(zero4), 0, 0, 0]
                    )
                    sc0 = is_gate_out.select(fx.Float32(g_sc4[0]), fx.Float32(u_sc4[0]))
                    ac = _fma_acc4(accs, t0, sc0, pin=False)
                    t3 = rocdl.mfma_f32_16x16x32_bf16(
                        T.f32x4, [_raw(b_use[3]), _raw(a_raws[3]), _raw(zero4), 0, 0, 0]
                    )
                    sc1 = is_gate_out.select(fx.Float32(g_sc4[1]), fx.Float32(u_sc4[1]))
                    ac = _fma_acc4(ac, t1, sc1, pin=False)
                    sc2 = is_gate_out.select(fx.Float32(g_sc4[2]), fx.Float32(u_sc4[2]))
                    ac = _fma_acc4(ac, t2, sc2, pin=False)
                    sc3 = is_gate_out.select(fx.Float32(g_sc4[3]), fx.Float32(u_sc4[3]))
                    ac = _fma_acc4(ac, t3, sc3, pin=True)
                    return ac

                accs = [fx.Float32(0.0) for _ in range_constexpr(4)]
                if const_expr(UNROLL_FAST):
                    cur_g_sc = fx.Vector(
                        _rocdl.ptr_s_buffer_load(v4f, sc_g_rsrc, i32_0, aux=aux0)
                    )
                    cur_u_sc = fx.Vector(
                        _rocdl.ptr_s_buffer_load(v4f, sc_u_rsrc, i32_0, aux=aux0)
                    )
                    for j_c in range_constexpr(CHUNKS):
                        st_idx = j_c % ST
                        st_byte = st_idx * STAGE_BYTES
                        st_lds = _uni(wave_lds + fx.Int32(st_byte))
                        younger = min(CHUNKS, j_c + ST) - 1 - j_c
                        rocdl.s_waitcnt(vmcnt=DMAS_TOT * younger)
                        rocdl.sched_barrier(0)
                        if const_expr(j_c + ST < CHUNKS):
                            # lgkmcnt(4): the four W1 reads (issued first) have returned, so W(j + ST) may overwrite
                            # them while the token reads are in flight. Outstanding SMEM loads only make it stricter.
                            b_data = [
                                _lds_load_vec(
                                    rd_bases[s] + fx.Int32(st_byte), T.i32, 2, align=8
                                )
                                for s in range_constexpr(4)
                            ]
                            a_raws = [
                                _lds_load_vec(
                                    a_rd_base + fx.Int32(st_byte + s * 64),
                                    T.bf16,
                                    8,
                                    align=16,
                                )
                                for s in range_constexpr(4)
                            ]
                            rocdl.s_waitcnt(lgkmcnt=4)
                            rocdl.sched_barrier(0)
                            issue_w_dyn(fx.Int32(j_c + ST), st_lds)
                            rocdl.s_waitcnt(lgkmcnt=0)
                            rocdl.sched_barrier(0)
                            issue_a_dyn(fx.Int32(j_c + ST), st_lds)
                        else:
                            a_raws = [
                                _lds_load_vec(
                                    a_rd_base + fx.Int32(st_byte + s * 64),
                                    T.bf16,
                                    8,
                                    align=16,
                                )
                                for s in range_constexpr(4)
                            ]
                            b_data = [
                                _lds_load_vec(
                                    rd_bases[s] + fx.Int32(st_byte), T.i32, 2, align=8
                                )
                                for s in range_constexpr(4)
                            ]
                        rocdl.sched_barrier(0)
                        g_sc_use, u_sc_use = cur_g_sc, cur_u_sc
                        if const_expr(j_c + 1 < CHUNKS):
                            nxt_off = _raw(fx.Int32((j_c + 1) * 16))
                            cur_g_sc = fx.Vector(
                                _rocdl.ptr_s_buffer_load(
                                    v4f, sc_g_rsrc, nxt_off, aux=aux0
                                )
                            )
                            cur_u_sc = fx.Vector(
                                _rocdl.ptr_s_buffer_load(
                                    v4f, sc_u_rsrc, nxt_off, aux=aux0
                                )
                            )
                        accs = compute_chunk_fast(
                            b_data, a_raws, g_sc_use, u_sc_use, accs
                        )
                        rocdl.sched_barrier(0)
                else:

                    def run_fast_dyn(j_i32, st_off_i32, acc_in, wait_vm, do_refill):
                        rocdl.s_waitcnt(vmcnt=wait_vm)
                        rocdl.sched_barrier(0)
                        b_data = [
                            _lds_load_vec(rd_bases[s] + st_off_i32, T.i32, 2, align=8)
                            for s in range_constexpr(4)
                        ]
                        a_raws = [
                            _lds_load_vec(
                                a_rd_base + st_off_i32 + fx.Int32(s * 64),
                                T.bf16,
                                8,
                                align=16,
                            )
                            for s in range_constexpr(4)
                        ]
                        if const_expr(do_refill):
                            rocdl.s_waitcnt(lgkmcnt=4)
                            rocdl.sched_barrier(0)
                            issue_w_dyn(
                                _uni(j_i32 + fx.Int32(ST)), _uni(wave_lds + st_off_i32)
                            )
                            rocdl.s_waitcnt(lgkmcnt=0)
                            rocdl.sched_barrier(0)
                            issue_a_dyn(
                                _uni(j_i32 + fx.Int32(ST)), _uni(wave_lds + st_off_i32)
                            )
                        rocdl.sched_barrier(0)
                        sc_off = _raw(_uni(j_i32 << fx.Int32(4)))
                        g_sc4 = fx.Vector(
                            _rocdl.ptr_s_buffer_load(v4f, sc_g_rsrc, sc_off, aux=aux0)
                        )
                        u_sc4 = fx.Vector(
                            _rocdl.ptr_s_buffer_load(v4f, sc_u_rsrc, sc_off, aux=aux0)
                        )
                        res = compute_chunk_fast(b_data, a_raws, g_sc4, u_sc4, acc_in)
                        rocdl.sched_barrier(0)
                        return res

                    if const_expr(CHUNKS > ST):
                        init_a = [_raw(accs[i]) for i in range_constexpr(4)]
                        for j_, st_a in range(
                            fx.Int32(0), fx.Int32(CHUNKS - ST), fx.Int32(1), init=init_a
                        ):
                            j_i32 = _uni(fx.Int32(j_))
                            st_off = (
                                fx.Int32(0)
                                if const_expr(ST == 1)
                                else _uni(
                                    (j_i32 & fx.Int32(ST - 1)) * fx.Int32(STAGE_BYTES)
                                )
                            )
                            al = [fx.Float32(st_a[i]) for i in range_constexpr(4)]
                            al = run_fast_dyn(
                                j_i32, st_off, al, DMAS_TOT * (ST - 1), True
                            )
                            res_a = yield [_raw(al[i]) for i in range_constexpr(4)]
                        accs = [fx.Float32(res_a[i]) for i in range_constexpr(4)]
                    for d in range_constexpr(ST):
                        j_c = CHUNKS - ST + d
                        st_off = fx.Int32((j_c % ST) * STAGE_BYTES)
                        accs = run_fast_dyn(
                            fx.Int32(j_c), st_off, accs, DMAS_TOT * (ST - 1 - d), False
                        )

                # Rows 4-15 are padding here.
                f_row_lt = _select4_from_sgprs(f03, row_m_c)
                fused_fast = (row_m < fx.Int32(4)).select(f_row_lt, i32_tokens)
                fused_out_r.store(fx.Vector.from_elements([fused_fast], fx.Int32))
                for i in range_constexpr(4):
                    acc_out_r[i].store(fx.Vector.from_elements([accs[i]], fx.Float32))
            else:
                # 5-16 valid rows: each lane reads its token row into VGPRs.
                stids_ptr = fx.inttoptr(
                    fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4),
                    _uni64(arg_stids),
                )
                fused_fb = fx.Int32(stids_ptr[(m_block_idx << fx.Int32(4)) + row_m])
                fused_out_r.store(fx.Vector.from_elements([fused_fb], fx.Int32))
                for j in range_constexpr(1, ST):
                    issue_w_dyn(fx.Int32(j), _uni(wave_lds + fx.Int32(j * STAGE_BYTES)))
                rocdl.sched_barrier(0)
                tok_fb = fused_fb & fx.Int32(0x00FFFFFF)
                a_voff_fb = (tok_fb < i32_tokens).select(
                    tok_fb * fx.Int32(K * 2)
                    + ((k_wave_base + (lg << fx.Int32(3))) << fx.Int32(1)),
                    x_bytes_i32,
                )

                def run_fb_chunk(j_i32, st_off_i32, accs, wait_vm, do_refill):
                    rocdl.s_waitcnt(vmcnt=wait_vm)
                    rocdl.sched_barrier(0)
                    a_base_soff = _uni(j_i32 << fx.Int32(8))
                    a_frags = [
                        _rocdl.raw_ptr_buffer_load(
                            v8bf,
                            x_rsrc,
                            _raw(a_voff_fb),
                            _raw(_uni(a_base_soff + fx.Int32(s * 64))),
                            aux=aux0,
                        )
                        for s in range_constexpr(4)
                    ]
                    b_raws = [
                        _lds_load_vec(rd_bases[s] + st_off_i32, T.i32, 2, align=8)
                        for s in range_constexpr(4)
                    ]
                    if const_expr(do_refill):
                        rocdl.s_waitcnt(lgkmcnt=0)
                        rocdl.sched_barrier(0)
                        issue_w_dyn(
                            _uni(j_i32 + fx.Int32(ST)), _uni(wave_lds + st_off_i32)
                        )
                    rocdl.sched_barrier(0)
                    sc_off = _raw(_uni(j_i32 << fx.Int32(4)))
                    g_sc4 = fx.Vector(
                        _rocdl.ptr_s_buffer_load(v4f, sc_g_rsrc, sc_off, aux=aux0)
                    )
                    u_sc4 = fx.Vector(
                        _rocdl.ptr_s_buffer_load(v4f, sc_u_rsrc, sc_off, aux=aux0)
                    )
                    tmps = []
                    for s in range_constexpr(4):
                        b8 = _fp8x8_to_bf16x8_exact(b_raws[s])
                        tmps.append(
                            rocdl.mfma_f32_16x16x32_bf16(
                                T.f32x4, [_raw(b8), a_frags[s], _raw(zero4), 0, 0, 0]
                            )
                        )
                    ac = accs
                    for s in range_constexpr(4):
                        sc_s = is_gate_out.select(
                            fx.Float32(g_sc4[s]), fx.Float32(u_sc4[s])
                        )
                        ac = _fma_acc4(ac, tmps[s], sc_s, pin=(s == 3))
                    rocdl.sched_barrier(0)
                    return ac

                accs = [fx.Float32(0.0) for _ in range_constexpr(4)]
                if const_expr(CHUNKS > ST):
                    init_a = [_raw(accs[i]) for i in range_constexpr(4)]
                    for j_, st_a in range(
                        fx.Int32(0), fx.Int32(CHUNKS - ST), fx.Int32(1), init=init_a
                    ):
                        j_i32 = _uni(fx.Int32(j_))
                        st_off = (
                            fx.Int32(0)
                            if const_expr(ST == 1)
                            else _uni(
                                (j_i32 & fx.Int32(ST - 1)) * fx.Int32(STAGE_BYTES)
                            )
                        )
                        al = [fx.Float32(st_a[i]) for i in range_constexpr(4)]
                        al = run_fb_chunk(j_i32, st_off, al, W_DMAS * (ST - 1), True)
                        res_a = yield [_raw(al[i]) for i in range_constexpr(4)]
                    accs = [fx.Float32(res_a[i]) for i in range_constexpr(4)]
                for d in range_constexpr(ST):
                    j_c = CHUNKS - ST + d
                    st_off = fx.Int32((j_c % ST) * STAGE_BYTES)
                    accs = run_fb_chunk(
                        fx.Int32(j_c), st_off, accs, W_DMAS * (ST - 1 - d), False
                    )
                for i in range_constexpr(4):
                    acc_out_r[i].store(fx.Vector.from_elements([accs[i]], fx.Float32))

            accs_final = [
                fx.Float32(acc_out_r[i].load()[0]) for i in range_constexpr(4)
            ]
            fused = fx.Int32(fused_out_r.load()[0])
            tok = fused & fx.Int32(0x00FFFFFF)
            slot = fused.shrui(fx.Int32(24))
            valid_tok = tok < i32_tokens

            # Cross-wave K reduction: each wave's partial sums go to the start of its own ring, whose copies have all
            # landed, so one barrier suffices.
            acc_vec = fx.Vector.from_elements(accs_final, fx.Float32)
            _lds_store_vec(acc_vec, wave_lds + (lane << fx.Int32(4)), T.f32, align=16)
            gpu.barrier()
            if (wid == fx.Int32(0)) & (lane < fx.Int32(32)):
                g_off = lane << fx.Int32(4)
                u_off = (lane + fx.Int32(32)) << fx.Int32(4)
                gs = accs_final
                u0 = fx.Vector(_lds_load_vec(lds_base + u_off, T.f32, 4, align=16))
                us = [fx.Float32(u0[i]) for i in range_constexpr(4)]
                for kw in range_constexpr(1, K_WAVES):
                    kw_off = fx.Int32(kw * WAVE_RING_BYTES)
                    gv = fx.Vector(
                        _lds_load_vec(lds_base + kw_off + g_off, T.f32, 4, align=16)
                    )
                    uv = fx.Vector(
                        _lds_load_vec(lds_base + kw_off + u_off, T.f32, 4, align=16)
                    )
                    gs = [gs[i] + fx.Float32(gv[i]) for i in range_constexpr(4)]
                    us = [us[i] + fx.Float32(uv[i]) for i in range_constexpr(4)]
                ys = silu_mul_batch(gs, us)
                _, _, lo_i32, hi_i32 = _pack_f32x4_to_bf16x2_pair(
                    ys[0], ys[1], ys[2], ys[3]
                )
                out_v2 = fx.Vector.from_elements([lo_i32, hi_i32], fx.Int32)
                if valid_tok:
                    inter_bytes = fx.Int64(i32_tokens) * fx.Int64(TOPK * INTER * 2)
                    inter_rsrc = _make_raw_rsrc(arg_inter, inter_bytes)
                    route_id = tok * fx.Int32(TOPK) + slot
                    col_n = g_row0 + (lg << fx.Int32(2))
                    inter_off = (route_id * fx.Int32(INTER) + col_n) << fx.Int32(1)
                    _rocdl.raw_ptr_buffer_store(
                        _raw(out_v2), inter_rsrc, _raw(inter_off), i32_0, aux=aux0
                    )

        # The first min(grid, 32) workgroups zero ``out`` for stage 2's atomics.
        zero_ctas = _uni(fx.min(i32_grid, fx.Int32(32)))
        if bx < zero_ctas:
            out_bytes_i64 = fx.Int64(i32_tokens) * fx.Int64(K * 2)
            out_rsrc = _make_raw_rsrc(arg_out, out_bytes_i64)
            total_v16 = i32_tokens * fx.Int32((K * 2) // 16)
            step_v16 = zero_ctas * fx.Int32(BLOCK_THREADS)
            z4 = fx.Vector.filled(4, 0, fx.Int32)
            aux0_z = _i32_attr(0)
            for idx_ in range(bx * fx.Int32(BLOCK_THREADS) + tid, total_v16, step_v16):
                idx = fx.Int32(idx_)
                _rocdl.raw_ptr_buffer_store(
                    _raw(z4),
                    out_rsrc,
                    _raw(idx << fx.Int32(4)),
                    _raw(fx.Int32(0)),
                    aux=aux0_z,
                )

    @flyc.jit
    def launch_decode_gemm1(
        arg_x: fx.Int64,
        arg_w1: fx.Int64,
        arg_w1_scale: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_stids: fx.Int64,
        i32_tokens: fx.Int32,
        i32_grid: fx.Int32,
        arg_inter: fx.Int64,
        arg_out: fx.Int64,
        stream: fx.Stream,
    ):
        decode_gemm1_kernel(
            arg_x,
            arg_w1,
            arg_w1_scale,
            arg_eids,
            arg_cumsum,
            arg_stids,
            i32_tokens,
            i32_grid,
            arg_inter,
            arg_out,
        ).launch(
            grid=(fx.Int64(i32_grid), 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream
        )

    launch_decode_gemm1.compile_hints = {
        "llvm_options": {
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        }
    }
    return launch_decode_gemm1


@functools.cache
def compile_decode_gemm2_fp8_b32(*, N_OUT: int, K: int, TOPK: int):
    """Stage 2: ``out[token] += w_route * (inter[route] W2^T)`` with bf16 atomics into the zeroed ``out``."""
    assert K % 32 == 0 and K <= DECODE_MAX_INTER
    TILE_N2 = NUM_WAVES * 32
    assert N_OUT % TILE_N2 == 0

    NUM_N_BLOCKS = N_OUT // TILE_N2
    BLOCK_THREADS = NUM_WAVES * WAVE_SIZE
    K_BLOCKS = K // 32
    N_SC_ROWS = N_OUT // 32
    EXPERT_W2_BYTES = N_OUT * K
    EXPERT_SC_ELEMS = N_SC_ROWS * K_BLOCKS
    SLAB_W2_BYTES = 32 * K
    LDS_BYTES = NUM_WAVES * SLAB_W2_BYTES

    kname = f"decode_gemm2_fp8_b32_n{N_OUT}_k{K}_tk{TOPK}"

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, LDS_BYTES, 16]

    @flyc.kernel(name=kname, known_block_size=[BLOCK_THREADS, 1, 1])
    def decode_gemm2_kernel(
        arg_inter: fx.Int64,
        arg_w2: fx.Int64,
        arg_w2_scale: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_stids: fx.Int64,
        i32_tokens: fx.Int32,
        arg_sweights: fx.Int64,
        arg_out: fx.Int64,
    ):
        lds_base = fx.Int32(
            fx.ptrtoint(fx.SharedAllocator().allocate(SharedStorage).peek().raw.ptr)
        )
        tid = fx.Int32(gpu.thread_id("x"))
        bx = _uni(fx.Int32(gpu.block_id("x")))
        lane = tid & fx.Int32(WAVE_SIZE - 1)
        wid = _uni(tid.shrui(fx.Int32(6)))

        cumsum0 = _s_load_i32(arg_cumsum)
        total_m_blocks = _uni(cumsum0.shrui(fx.Int32(4)))
        bound = _uni(total_m_blocks * fx.Int32(NUM_N_BLOCKS))

        if bx < bound:
            tile = _uni(_xcd_remap(bx, bound))
            m_block_idx = _uni(_udiv(tile, NUM_N_BLOCKS))
            n_block_idx = _uni(_umod(tile, NUM_N_BLOCKS))

            e = _s_load_i32(arg_eids, m_block_idx)
            aux_b = _i32_attr(WEIGHT_AUX)
            aux0 = _i32_attr(0)
            sz16 = _raw(fx.Int32(16))
            i32_0 = _raw(fx.Int32(0))
            v8bf = T.vec(8, T.bf16)
            v2bf = T.vec(2, T.bf16)
            zero4 = fx.Vector.filled(4, 0.0, fx.Float32)

            wave_n0 = _uni(n_block_idx * fx.Int32(TILE_N2) + wid * fx.Int32(32))
            sc_row0 = _uni(wave_n0.shrui(fx.Int32(5)))

            w2_wave_base = (
                arg_w2
                + fx.Int64(e) * fx.Int64(EXPERT_W2_BYTES)
                + fx.Int64(wave_n0) * fx.Int64(K)
            )
            w2_rsrc = _make_raw_rsrc(w2_wave_base, fx.Int64(SLAB_W2_BYTES))

            sc_base = arg_w2_scale + (
                fx.Int64(e) * fx.Int64(EXPERT_SC_ELEMS)
                + fx.Int64(sc_row0) * fx.Int64(K_BLOCKS)
            ) * fx.Int64(4)
            sc_rsrc = _make_raw_rsrc(sc_base, fx.Int64(K_BLOCKS * 4))

            wave_lds = _uni(lds_base + wid * fx.Int32(SLAB_W2_BYTES))
            row_m = lane & fx.Int32(15)
            lg = lane.shrui(fx.Int32(4))
            dma_voff = _raw(lane << fx.Int32(4))

            # The row's sorted id and weight are loaded before the W2 copies, so the intermediate loads that depend
            # on them do not wait behind W2.
            sorted_pos = (m_block_idx << fx.Int32(4)) + row_m
            stids_ptr = fx.inttoptr(
                fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), _uni64(arg_stids)
            )
            fused = fx.Int32(stids_ptr[sorted_pos])
            sw_ptr = fx.inttoptr(
                fx.PointerType.get(T.f32, fx.AddressSpace.Global, 4),
                _uni64(arg_sweights),
            )
            route_w = fx.Float32(sw_ptr[sorted_pos])
            rocdl.sched_barrier(0)

            for d in range_constexpr(K_BLOCKS):
                _rocdl.raw_ptr_buffer_load_async_lds(
                    w2_rsrc,
                    _lds_llvm_ptr(wave_lds + fx.Int32(d * 1024)),
                    sz16,
                    dma_voff,
                    _raw(fx.Int32(d * 1024)),
                    i32_0,
                    aux=aux_b,
                )
            scales = [
                fx.Float32(
                    _rocdl.ptr_s_buffer_load(
                        T.f32, sc_rsrc, _raw(fx.Int32(kb * 4)), aux=aux0
                    )
                )
                for kb in range_constexpr(K_BLOCKS)
            ]
            rocdl.sched_barrier(0)

            out_bytes_i64 = fx.Int64(i32_tokens) * fx.Int64(N_OUT * 2)
            out_rsrc = _make_raw_rsrc(arg_out, out_bytes_i64)

            tok = fused & fx.Int32(0x00FFFFFF)
            slot = fused.shrui(fx.Int32(24))
            valid_tok = tok < i32_tokens

            inter_bytes_i32 = _uni(i32_tokens * fx.Int32(TOPK * K * 2))
            inter_rsrc = _make_raw_rsrc(arg_inter, fx.Int64(inter_bytes_i32))
            route_id = tok * fx.Int32(TOPK) + slot
            a_voff_base = valid_tok.select(
                (route_id * fx.Int32(K) + (lg << fx.Int32(3))) << fx.Int32(1),
                inter_bytes_i32,
            )

            out_voff = (
                tok * fx.Int32(N_OUT) + wave_n0 + (lg << fx.Int32(2))
            ) << fx.Int32(1)

            def emit_atomic_16(acc_list, col_byte_soff):
                pk0, pk1, _, _ = _pack_f32x4_to_bf16x2_pair(
                    acc_list[0] * route_w,
                    acc_list[1] * route_w,
                    acc_list[2] * route_w,
                    acc_list[3] * route_w,
                )
                _rocdl.raw_ptr_buffer_atomic_fadd(
                    v2bf,
                    _raw(pk0),
                    out_rsrc,
                    _raw(out_voff),
                    _raw(fx.Int32(col_byte_soff)),
                    aux=aux0,
                )
                _rocdl.raw_ptr_buffer_atomic_fadd(
                    v2bf,
                    _raw(pk1),
                    out_rsrc,
                    _raw(out_voff),
                    _raw(fx.Int32(col_byte_soff + 4)),
                    aux=aux0,
                )

            a_frags = [
                _rocdl.raw_ptr_buffer_load(
                    v8bf,
                    inter_rsrc,
                    _raw(a_voff_base),
                    _raw(fx.Int32(kb * 64)),
                    aux=aux0,
                )
                for kb in range_constexpr(K_BLOCKS)
            ]
            # The W2 copies (and the stids/sweights loads) are older than the K_BLOCKS intermediate loads in the
            # VMEM queue: vmcnt(K_BLOCKS) waits for W2 in LDS only.
            rocdl.s_waitcnt(vmcnt=K_BLOCKS)
            rocdl.sched_barrier(0)

            base_off0 = row_m * fx.Int32(K) + (lg << fx.Int32(3))
            base_off1 = (row_m + fx.Int32(16)) * fx.Int32(K) + (lg << fx.Int32(3))
            b0_all = [
                _lds_load_vec(
                    wave_lds + base_off0 + fx.Int32(kb * 32), T.i32, 2, align=8
                )
                for kb in range_constexpr(K_BLOCKS)
            ]
            b1_all = [
                _lds_load_vec(
                    wave_lds + base_off1 + fx.Int32(kb * 32), T.i32, 2, align=8
                )
                for kb in range_constexpr(K_BLOCKS)
            ]
            acc0 = [fx.Float32(0.0) for _ in range_constexpr(4)]
            acc1 = [fx.Float32(0.0) for _ in range_constexpr(4)]
            t0_list = []
            t1_list = []
            for kb in range_constexpr(K_BLOCKS):
                b8_0 = _fp8x8_to_bf16x8_exact(b0_all[kb])
                b8_1 = _fp8x8_to_bf16x8_exact(b1_all[kb])
                t0 = rocdl.mfma_f32_16x16x32_bf16(
                    T.f32x4, [_raw(b8_0), a_frags[kb], _raw(zero4), 0, 0, 0]
                )
                t1 = rocdl.mfma_f32_16x16x32_bf16(
                    T.f32x4, [_raw(b8_1), a_frags[kb], _raw(zero4), 0, 0, 0]
                )
                t0_list.append(t0)
                t1_list.append(t1)
                if const_expr(kb >= 1):
                    acc0 = _fma_acc4(acc0, t0_list[kb - 1], scales[kb - 1], pin=False)
                    acc1 = _fma_acc4(acc1, t1_list[kb - 1], scales[kb - 1], pin=False)
            acc0 = _fma_acc4(
                acc0, t0_list[K_BLOCKS - 1], scales[K_BLOCKS - 1], pin=True
            )
            acc1 = _fma_acc4(
                acc1, t1_list[K_BLOCKS - 1], scales[K_BLOCKS - 1], pin=True
            )
            if valid_tok:
                emit_atomic_16(acc0, 0)
                emit_atomic_16(acc1, 32)

    @flyc.jit
    def launch_decode_gemm2(
        arg_inter: fx.Int64,
        arg_w2: fx.Int64,
        arg_w2_scale: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_stids: fx.Int64,
        i32_tokens: fx.Int32,
        arg_sweights: fx.Int64,
        arg_out: fx.Int64,
        i32_grid: fx.Int32,
        stream: fx.Stream,
    ):
        decode_gemm2_kernel(
            arg_inter,
            arg_w2,
            arg_w2_scale,
            arg_eids,
            arg_cumsum,
            arg_stids,
            i32_tokens,
            arg_sweights,
            arg_out,
        ).launch(
            grid=(fx.Int64(i32_grid), 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream
        )

    launch_decode_gemm2.compile_hints = {
        "llvm_options": {
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        }
    }
    return launch_decode_gemm2
