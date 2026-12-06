# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors

"""gfx950 page-size-1 persistent MLA decode stage-1 kernel (Candidate B2):
four compute waves, split-N QK (16x16x128) + split-D PV (32x32x64), BLOCK_N=64.
"""

import math
import os
import types

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith as mlir_arith
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as as_mlir_value

from .. import buffer_ops
from ..buffer_ops import _ptr8_to_v4i32
from ..mla_gfx1250.mla_common import _drain
from ..tensor_shim import buf_load_scalar, ptr_buf_tensor, ptr_rsrc

WAVE_SIZE = 64
NUM_WAVES = 4
BLOCK_THREADS = NUM_WAVES * WAVE_SIZE
MAX_ROWS = 128

QK_NOPE_HEAD_DIM = 512
QK_ROPE_HEAD_DIM = 64
QK_HEAD_DIM = QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM
V_HEAD_DIM = QK_NOPE_HEAD_DIM
QK_K_STEPS_128 = 5  # 4 x 128 latent + 1 x 64 RoPE
PV_LOCAL_DC = (V_HEAD_DIM // 32) // NUM_WAVES  # 4 chunks of 32 dims per wave

PV_PREFETCH = 1
QK_PREFETCH = 1

KV_TILE_TOKENS = 64
KV_COLS = QK_HEAD_DIM // 16
TOKEN_GROUP = 16
COLUMN_GROUP = 4
BLOCK_BYTES = TOKEN_GROUP * COLUMN_GROUP * 16  # 1024
COLUMN_GROUPS = KV_COLS // COLUMN_GROUP  # 9
TOKEN_GROUP_BYTES = COLUMN_GROUPS * BLOCK_BYTES  # 9216
KV_TILE_BYTES = (KV_TILE_TOKENS // TOKEN_GROUP) * TOKEN_GROUP_BYTES  # 36864
assert KV_TILE_TOKENS // TOKEN_GROUP == NUM_WAVES
COLS_PER_WAVE = COLUMN_GROUPS  # 9 DMAs per wave per tile

INDEX_STAGES = 4
INDEX_SLOT_BYTES = KV_TILE_TOKENS * 4  # 256 (shared across all 4 waves)
INDEX_RING_BYTES = INDEX_STAGES * INDEX_SLOT_BYTES  # 1024

LDS_CAPACITY = 160 * 1024  # 163840
P_STAGES = 2
M_STAGES = 2
MAX_VMCNT = 63

# Epilogue stages 32 rows x 64 fp32 cols per wave in KV slot 3 (36864 B):
# 4 waves x 32 rows x (64*4 + 16) = 34816 B <= 36864 B.
STAGE_COLUMNS = 64
STAGE_BYTES_PER_WAVE = 32 * (STAGE_COLUMNS * 4 + 16)
assert NUM_WAVES * STAGE_BYTES_PER_WAVE <= KV_TILE_BYTES

WORK_INFO_DWORDS = 8
LOG2E = math.log2(math.e)
LN2 = math.log(2.0)
P_BIAS_LOG2 = 8.0
REFERENCE_HEADROOM_LOG2 = 40.0
MAX_SHIFT_LOG2 = 90.0
UNIT_E8M0_X4 = 0x7F7F7F7F
AMAX_CHAINS = 8
_DEFAULT_STREAM = fx.Stream(None)


def _asm(text, operands=(), constraints=""):
    llvm.inline_asm(
        None,
        [as_mlir_value(x) for x in operands],
        text,
        constraints,
        has_side_effects=True,
    )


def _pin(vectors, register_class):
    raw = [as_mlir_value(v) for v in vectors]
    n = len(raw)
    if n == 0:
        return []
    if n == 1:
        return [
            Vec(
                llvm.inline_asm(
                    raw[0].type, raw, "", f"={register_class},0", has_side_effects=True
                )
            )
        ]
    struct_ty = ir.Type.parse(
        "!llvm.struct<(" + ", ".join(str(r.type) for r in raw) + ")>"
    )
    pinned = llvm.inline_asm(
        struct_ty,
        raw,
        "",
        ",".join([f"={register_class}"] * n + [str(i) for i in range(n)]),
        has_side_effects=True,
    )
    return [Vec(llvm.extractvalue(raw[i].type, pinned, [i])) for i in range(n)]


def _anchor(value):
    raw = as_mlir_value(value)
    pinned = llvm.inline_asm(raw.type, [raw], "", "=v,0", has_side_effects=True)
    if isinstance(value, (Vec, fx.Numeric)):
        return type(value)(pinned)
    return pinned


def _scalar_fma(a, b, c):
    return fx.Float32(
        llvm.inline_asm(
            T.f32,
            [as_mlir_value(a), as_mlir_value(b), as_mlir_value(c)],
            "v_fma_f32 $0, $1, $2, $3",
            "=v,v,v,v",
            has_side_effects=True,
        )
    )


def _wait_vmcnt_and_barrier(vmcnt):
    _asm(f"s_waitcnt vmcnt({vmcnt}) lgkmcnt(0)\ns_barrier", (), "~{memory}")


def _barrier():
    _asm("s_waitcnt lgkmcnt(0)\ns_barrier", (), "~{memory}")


def _wait_vmcnt(vmcnt):
    _asm(f"s_waitcnt vmcnt({vmcnt})", (), "~{memory}")


def _p_swizzle_chunk(row, chunk):
    r_hi = row >> 3
    r2 = (row >> 2) & 1
    r1 = (row >> 1) & 1
    r0 = row & 1
    b4 = r2
    b3 = r1
    b2 = r0 ^ r2
    b1 = ((chunk >> 1) & 1) ^ r1
    b0 = (chunk & 1) ^ r0
    return (r_hi << 5) | (b4 << 4) | (b3 << 3) | (b2 << 2) | (b1 << 1) | b0


def _swap16_pair(v_f32):
    v_i32 = as_mlir_value(fx.Float32(v_f32).bitcast(fx.Int32))
    pair_ty = ir.Type.parse("!llvm.struct<(i32, i32)>")
    swapped = rocdl.permlane16_swap(pair_ty, v_i32, v_i32, False, True)
    lhs = fx.Int32(llvm.extractvalue(T.i32, swapped, [0])).bitcast(fx.Float32)
    rhs = fx.Int32(llvm.extractvalue(T.i32, swapped, [1])).bitcast(fx.Float32)
    return lhs, rhs


def _swap32_pair(v_f32):
    v_i32 = as_mlir_value(fx.Float32(v_f32).bitcast(fx.Int32))
    pair_ty = ir.Type.parse("!llvm.struct<(i32, i32)>")
    swapped = rocdl.permlane32_swap(pair_ty, v_i32, v_i32, False, True)
    lhs = fx.Int32(llvm.extractvalue(T.i32, swapped, [0])).bitcast(fx.Float32)
    rhs = fx.Int32(llvm.extractvalue(T.i32, swapped, [1])).bitcast(fx.Float32)
    return lhs, rhs


def _reduce4_max(v_f32):
    a, b = _swap16_pair(v_f32)
    m = fx.Float32(a).maximumf(fx.Float32(b))
    c, d = _swap32_pair(m)
    return fx.Float32(c).maximumf(fx.Float32(d))


def _reduce4_sum(v_f32, fm_fast):
    with fx.fastmath(fm_fast):
        a, b = _swap16_pair(v_f32)
        s = fx.Float32(a) + fx.Float32(b)
        c, d = _swap32_pair(s)
        return fx.Float32(c) + fx.Float32(d)


def _reduce4_max_i32(v_i32):
    a, b = _swap16_pair(fx.Int32(v_i32).bitcast(fx.Float32))
    ai, bi = a.bitcast(fx.Int32), b.bitcast(fx.Int32)
    m = (ai > bi).select(ai, bi)
    c, d = _swap32_pair(m.bitcast(fx.Float32))
    ci, di = c.bitcast(fx.Int32), d.bitcast(fx.Int32)
    return (ci > di).select(ci, di)


def _bf16_pair_amax_bits(words):
    def magnitude(word):
        return Vec.from_elements(
            [fx.Int32(word) & fx.Int32(0x7FFF7FFF)], fx.Int32
        ).bitcast(fx.Int16)

    def pk_max(a, b):
        return Vec(mlir_arith.maxsi(as_mlir_value(a), as_mlir_value(b)))

    chains = [magnitude(word) for word in words[:AMAX_CHAINS]]
    for i in range(AMAX_CHAINS, len(words)):
        chains[i % AMAX_CHAINS] = pk_max(chains[i % AMAX_CHAINS], magnitude(words[i]))
    while len(chains) > 1:
        chains = [pk_max(a, b) for a, b in zip(chains[0::2], chains[1::2])]
    return fx.Int32(chains[0].bitcast(fx.Int32)[0])


def _exp_pack_stepper(ctx, scores, rm, rf, running_sums, out):
    """Compute exp2 + FP8 pack + running_sum for tile j during QK(j+1).
    Does NOT issue LDS writes during ks=0..3 so K/Q lgkmcnt waits stay exact.
    Returns (new_sums, p_words) in out."""
    neg_inf = fx.Float32(float("-inf"))
    new_sums = []
    p_words = []
    for mt in range(ctx.m_tiles_16):
        nmax = rm[mt]
        nref = rf[mt]
        has_sc = nmax != neg_inf
        sh = has_sc.select(nmax - nref - fx.Float32(P_BIAS_LOG2), fx.Float32(0.0))
        sh = sh.maximumf(fx.Float32(-127.0)).minimumf(fx.Float32(MAX_SHIFT_LOG2))
        bi = has_sc.select(fx.Float32(P_BIAS_LOG2) - nmax, fx.Float32(0.0))
        s_mt = scores[mt]
        sc = ctx.score_scales[mt]
        a0 = _scalar_fma(s_mt[0], sc, bi)
        a1 = _scalar_fma(s_mt[1], sc, bi)
        a2 = _scalar_fma(s_mt[2], sc, bi)
        a3 = _scalar_fma(s_mt[3], sc, bi)
        yield
        p0 = _anchor(fx.Float32(rocdl.exp2(T.f32, a0.ir_value())))
        p1 = _anchor(fx.Float32(rocdl.exp2(T.f32, a1.ir_value())))
        yield
        p2 = _anchor(fx.Float32(rocdl.exp2(T.f32, a2.ir_value())))
        p3 = _anchor(fx.Float32(rocdl.exp2(T.f32, a3.ir_value())))
        yield
        w = rocdl.cvt_pk_fp8_f32(
            T.i32,
            as_mlir_value(p0),
            as_mlir_value(p1),
            as_mlir_value(fx.Int32(0)),
            0,
        )
        w = fx.Int32(
            rocdl.cvt_pk_fp8_f32(T.i32, as_mlir_value(p2), as_mlir_value(p3), w, 1)
        )
        p_words.append(w)
        with fx.fastmath(ctx.fm_fast):
            lsum = (p0 + p1) + (p2 + p3)
            wt = fx.Float32(rocdl.exp2(T.f32, sh.ir_value()))
            new_sums.append(_anchor(running_sums[mt] + lsum * wt))
        yield
    out.extend([new_sums, p_words])


def _global_max_stepper(ctx, m4s, running_maxes, references, out):
    """Pure-VALU global max stepper from pre-read 4-wave local maxes m4s."""
    neg_inf = fx.Float32(float("-inf"))
    new_maxes = []
    new_refs = []
    for mt in range(ctx.m_tiles_16):
        m4 = m4s[mt]
        m01 = fx.Float32(m4[0]).maximumf(fx.Float32(m4[1]))
        m23 = fx.Float32(m4[2]).maximumf(fx.Float32(m4[3]))
        row_max = m01.maximumf(m23)
        new_max = _anchor(
            running_maxes[mt].maximumf(fmath.ceil(row_max * ctx.score_scales[mt]))
        )
        new_ref = _anchor(
            (references[mt] == neg_inf).select(
                new_max + fx.Float32(REFERENCE_HEADROOM_LOG2), references[mt]
            )
        )
        new_maxes.append(new_max)
        new_refs.append(new_ref)
        yield
    out.extend([new_maxes, new_refs])


def _get_q_lds_steps(m_tiles_16):
    env_q_lds = os.environ.get("B2_Q_LDS_STEPS")
    if env_q_lds is not None:
        return int(env_q_lds)
    return 1 if m_tiles_16 >= 5 else 0


def _launch_b2_impl(
    ptr_r,
    ptr_lse,
    ptr_final,
    ptr_final_lse,
    ptr_q,
    ptr_kv,
    kv_page_indices,
    work_indptr,
    work_info_set,
    q_scale,
    kv_scale,
    softmax_scale,
    num_pages,
    num_page_indices,
    total_q,
    num_split_rows,
    num_q_heads,
    max_seqlen_q,
    causal,
    write_final_lse,
    q_bf16,
    num_cus,
    stream,
    split_bf16,
    mask_keys,
    occ,
):
    rows_max = num_q_heads * max_seqlen_q
    assert 1 <= rows_max <= MAX_ROWS
    m_tiles_16 = -(-rows_max // 16)
    m_blocks = -(-rows_max // 32)
    p_rows = m_blocks * 32
    p_slot_bytes = p_rows * 64
    m_slot_bytes = p_rows * 16

    q_lds_steps = _get_q_lds_steps(m_tiles_16)
    reg_q_steps = QK_K_STEPS_128 - q_lds_steps
    q_step_bytes = m_tiles_16 * 2048
    q_lds_bytes = q_lds_steps * q_step_bytes
    valid_slot_bytes = KV_TILE_TOKENS * 4 if mask_keys else 0

    lds_budget = LDS_CAPACITY // occ
    if occ >= 2:
        kv_stages = 2
    elif (
        4 * KV_TILE_BYTES
        + INDEX_RING_BYTES
        + P_STAGES * p_slot_bytes
        + M_STAGES * m_slot_bytes
        + 4 * valid_slot_bytes
        + q_lds_bytes
        <= lds_budget
    ):
        kv_stages = 4
    else:
        kv_stages = 3
    kv_lookahead = 2 if kv_stages == 2 else (kv_stages - 1)
    index_lookahead = kv_lookahead + 2
    index_ring_base = kv_stages * KV_TILE_BYTES
    p_ring_base = index_ring_base + INDEX_RING_BYTES
    m_ring_base = p_ring_base + P_STAGES * p_slot_bytes
    valid_ring_base = m_ring_base + M_STAGES * m_slot_bytes
    q_ring_base = valid_ring_base + kv_stages * valid_slot_bytes
    lds_bytes = q_ring_base + q_lds_bytes
    assert lds_bytes <= lds_budget, f"LDS {lds_bytes} > budget {lds_budget} (occ={occ})"

    # Pin register Q operands to AGPRs (like mla_pagesize1_fp8_fp8.py): MFMA
    # reads Q directly from AGPRs with zero copies, leaving VGPRs for PV outs
    # and softmax state.
    agpr_q_count = min(m_tiles_16 * reg_q_steps, 30)
    q_row_bytes = num_q_heads * QK_HEAD_DIM * (2 if q_bf16 else 1)

    @flyc.kernel(known_block_size=[BLOCK_THREADS, 1, 1])
    def kernel(
        ptr_r: fx.Pointer,
        ptr_lse: fx.Pointer,
        ptr_final: fx.Pointer,
        ptr_final_lse: fx.Pointer,
        ptr_q: fx.Pointer,
        ptr_kv: fx.Pointer,
        kv_page_indices: fx.Pointer,
        work_indptr: fx.Pointer,
        work_info_set: fx.Pointer,
        q_scale: fx.Pointer,
        kv_scale: fx.Pointer,
        softmax_scale: fx.Float32,
        num_pages: fx.Int32,
        num_page_indices: fx.Int32,
        total_q: fx.Int32,
        num_split_rows: fx.Int32,
    ):
        fm_fast = (
            fx.FastMathFlags.nnan
            | fx.FastMathFlags.nsz
            | fx.FastMathFlags.arcp
            | fx.FastMathFlags.contract
            | fx.FastMathFlags.afn
            | fx.FastMathFlags.reassoc
        )
        kv_descale = ptr_buf_tensor(kv_scale, fx.Float32)[0]
        score_scale_log2e = softmax_scale * kv_descale * fx.Float32(LOG2E)
        if const_expr(not q_bf16):
            score_scale_log2e = (
                score_scale_log2e * ptr_buf_tensor(q_scale, fx.Float32)[0]
            )

        arena = fx.SharedAllocator(static=False)
        arena.allocate(lds_bytes)
        lds_addr0 = fx.Int32(fx.ptrtoint(arena.base_ptr))
        lds_bytes_ty = fx.PointerType.get(
            elem_ty=fx.Int8.ir_type, address_space=fx.AddressSpace.Shared, alignment=16
        )
        lds_i32_ty = fx.PointerType.get(
            elem_ty=fx.Int32.ir_type, address_space=fx.AddressSpace.Shared, alignment=4
        )
        v4i32_ty = Vec.make_type(4, fx.Int32)
        v4f32_ty = Vec.make_type(4, fx.Float32)
        v16f32_ty = Vec.make_type(16, fx.Float32)

        def lds_ptr(addr):
            return fx.inttoptr(lds_bytes_ty, addr)

        def lds_read_b128(addr):
            return Vec(fx.ptr_load(lds_ptr(addr), result_type=v4i32_ty))

        def lds_read_b32(addr):
            return fx.Int32(
                fx.ptr_load(fx.inttoptr(lds_i32_ty, addr), result_type=T.i32)
            )

        def lds_write_b32(addr, val):
            fx.ptr_store(val, fx.inttoptr(lds_i32_ty, addr))

        tid = fx.Int32(fx.thread_idx.x)
        worker = fx.Int32(fx.block_idx.x)
        wave_id = fx.Int32(rocdl.readfirstlane(T.i32, (tid >> 6).ir_value()))
        lane = tid & (WAVE_SIZE - 1)
        half = lane >> 5
        l32 = lane & 31
        qgrp = lane >> 4
        r16 = lane & 15

        kv_rsrc = _ptr8_to_v4i32(
            ptr_rsrc(ptr_kv, num_records_bytes=fx.Int64(num_pages) * QK_HEAD_DIM)
        )
        idx_rsrc = _ptr8_to_v4i32(
            ptr_rsrc(kv_page_indices, num_records_bytes=fx.Int64(num_page_indices) * 4)
        )
        q_rsrc = ptr_rsrc(ptr_q, num_records_bytes=fx.Int64(total_q) * q_row_bytes)
        final_rsrc = ptr_rsrc(
            ptr_final,
            num_records_bytes=fx.Int64(total_q) * (num_q_heads * V_HEAD_DIM * 2),
        )
        final_lse_rsrc = ptr_rsrc(
            ptr_final_lse, num_records_bytes=fx.Int64(total_q) * (num_q_heads * 4)
        )
        split_elem_bytes = 2 if split_bf16 else 4
        split_rsrc = ptr_rsrc(
            ptr_r,
            num_records_bytes=fx.Int64(num_split_rows)
            * (num_q_heads * V_HEAD_DIM * split_elem_bytes),
        )
        split_lse_rsrc = ptr_rsrc(
            ptr_lse, num_records_bytes=fx.Int64(num_split_rows) * (num_q_heads * 4)
        )
        work_info_rsrc = ptr_rsrc(work_info_set)

        k_cg_off = (qgrp >> 1) * BLOCK_BYTES + r16 * 64
        k_c_in = [(((qgrp & 1) * 2 + e) ^ (r16 >> 2)) * 16 for e in range_constexpr(2)]

        tr_block = lane >> 4
        tr_slot = lane & 15
        tr_r = tr_slot >> 1
        tr_lane_offsets = [
            half * (2 * TOKEN_GROUP_BYTES)
            + tr_r * 64
            + (((dc_parity * 2 + (tr_block & 1)) ^ (tr_r >> 2)) * 16)
            + (tr_slot & 1) * 8
            for dc_parity in range_constexpr(2)
        ]

        p_write_base = _p_swizzle_chunk(r16, wave_id) * 16 + qgrp * 4
        p_read_base = [
            _p_swizzle_chunk(l32, half * 2 + e) * 16 for e in range_constexpr(2)
        ]
        m_write_base = r16 * 16 + wave_id * 4
        m_read_base = r16 * 16
        q_lds_lane = lds_addr0 + q_ring_base + qgrp * 512 + r16 * 16

        kv_soffsets = [
            fx.Int32(j * COLUMN_GROUP * 16) for j in range_constexpr(COLS_PER_WAVE)
        ]
        kv_lane_column_bytes = ((lane & 3) ^ (lane >> 4)) * 16
        index_ring = lds_addr0 + index_ring_base
        p_ring = lds_addr0 + p_ring_base
        m_ring = lds_addr0 + m_ring_base
        valid_ring = lds_addr0 + valid_ring_base
        my_tg_offset = wave_id * TOKEN_GROUP_BYTES
        my_idx_offset = (wave_id * TOKEN_GROUP + (lane >> 2)) * 4

        def kv_slot_address(slot):
            return lds_addr0 + slot * KV_TILE_BYTES

        def kv_slot_after(slot, step):
            if const_expr(kv_stages in (2, 4)):
                return (slot + step) & (kv_stages - 1)
            s = slot + step
            return (s >= fx.Int32(kv_stages)).select(s - fx.Int32(kv_stages), s)

        def p_slot_address(tile_parity):
            return p_ring + tile_parity * p_slot_bytes

        def m_slot_address(tile_parity):
            return m_ring + tile_parity * m_slot_bytes

        def issue_page_indices(tile_start, index_slot):
            if wave_id == fx.Int32(0):
                _asm(
                    "s_mov_b32 m0, $2\ns_nop 0\nbuffer_load_dword $0, $1, 0 offen lds",
                    (
                        (tile_start + lane) * 4,
                        idx_rsrc,
                        index_ring + index_slot * INDEX_SLOT_BYTES,
                    ),
                    "v,s,s,~{m0},~{memory}",
                )

        def read_my_page_index(index_slot):
            return lds_read_b32(
                index_ring + index_slot * INDEX_SLOT_BYTES + my_idx_offset
            )

        def issue_my_kv(slot, page_index):
            if const_expr(mask_keys):
                valid_key = (page_index >= fx.Int32(0)) & (page_index < num_pages)
                voff = valid_key.select(
                    page_index * QK_HEAD_DIM + kv_lane_column_bytes, fx.Int32(-1)
                )
                if (lane & fx.Int32(3)) == fx.Int32(0):
                    lds_write_b32(
                        valid_ring + slot * valid_slot_bytes + my_idx_offset,
                        valid_key.select(fx.Int32(1), fx.Int32(0)),
                    )
            else:
                voff = page_index * QK_HEAD_DIM + kv_lane_column_bytes
            lines = []
            for j in range_constexpr(COLS_PER_WAVE):
                lines.append(f"s_mov_b32 m0, ${2 + COLS_PER_WAVE + j}")
                lines.append("s_nop 0")
                lines.append(f"buffer_load_dwordx4 $0, $1, ${2 + j} offen lds")
            base = kv_slot_address(slot) + my_tg_offset
            _asm(
                "\n".join(lines),
                [voff, kv_rsrc]
                + kv_soffsets
                + [base + j * BLOCK_BYTES for j in range_constexpr(COLS_PER_WAVE)],
                ",".join(["v", "s"] + ["s"] * (2 * COLS_PER_WAVE)) + ",~{m0},~{memory}",
            )

        def store_q_lds(ks, mt, packed):
            if wave_id == fx.Int32(0):
                addr = q_lds_lane + (ks - reg_q_steps) * q_step_bytes + mt * 2048
                fx.ptr_store(packed.shuffle(packed, [0, 1, 2, 3]), lds_ptr(addr))
                fx.ptr_store(packed.shuffle(packed, [4, 5, 6, 7]), lds_ptr(addr + 256))

        def load_q_lds(ks, mt):
            addr = q_lds_lane + (ks - reg_q_steps) * q_step_bytes + mt * 2048
            res = llvm.inline_asm(
                ir.Type.parse("!llvm.struct<(vector<4xi32>, vector<4xi32>)>"),
                [as_mlir_value(addr)],
                "ds_read_b128 $0, $2 offset:0\nds_read_b128 $1, $2 offset:256",
                "=&v,=&v,v,~{memory}",
                has_side_effects=True,
            )
            lo = Vec(llvm.extractvalue(v4i32_ty, res, [0]))
            hi = Vec(llvm.extractvalue(v4i32_ty, res, [1]))
            return lo.shuffle(hi, list(range(8)))

        def load_q_fp8(qo_start, safe_rows):
            is_lo = qgrp < fx.Int32(2)
            zero8 = fx.full(8, 0, fx.Int32)
            ops = []
            for mt in range_constexpr(m_tiles_16):
                row_base = (qo_start * num_q_heads + safe_rows[mt]) * QK_HEAD_DIM
                mt_ops = []
                for ks in range_constexpr(QK_K_STEPS_128):
                    if const_expr(ks < 4):
                        off = row_base + ks * 128 + qgrp * 32
                        lo = Vec(
                            buffer_ops.buffer_load(
                                q_rsrc, off >> 2, vec_width=4, dtype=fx.Int32
                            )
                        )
                        hi = Vec(
                            buffer_ops.buffer_load(
                                q_rsrc, (off + 16) >> 2, vec_width=4, dtype=fx.Int32
                            )
                        )
                        packed = lo.shuffle(hi, list(range(8)))
                    else:
                        off = row_base + 512 + (qgrp & 1) * 32
                        lo = Vec(
                            buffer_ops.buffer_load(
                                q_rsrc, off >> 2, vec_width=4, dtype=fx.Int32
                            )
                        )
                        hi = Vec(
                            buffer_ops.buffer_load(
                                q_rsrc, (off + 16) >> 2, vec_width=4, dtype=fx.Int32
                            )
                        )
                        raw8 = lo.shuffle(hi, list(range(8)))
                        packed = Vec.from_elements(
                            [
                                is_lo.select(raw8[i], zero8[i])
                                for i in range_constexpr(8)
                            ],
                            fx.Int32,
                        )
                    if const_expr(ks < reg_q_steps):
                        mt_ops.append(packed)
                    else:
                        store_q_lds(ks, mt, packed)
                if const_expr(len(mt_ops) > 0 and agpr_q_count > 0):
                    n_pin = min(len(mt_ops), max(0, agpr_q_count - len(ops)))
                    if const_expr(n_pin > 0):
                        mt_ops = _pin(mt_ops[:n_pin], "a") + mt_ops[n_pin:]
                ops.extend(mt_ops)
            return ops

        def load_q_bf16(qo_start, safe_rows):
            """Two-pass BF16 Q load/quantize: pass 1 computes row amax per K-step
            (only 16 BF16 words live at once); pass 2 quantizes each K-step and
            pins straight to AGPRs, avoiding prologue VGPR spills."""
            is_lo = qgrp < fx.Int32(2)
            zero8 = fx.full(8, 0, fx.Int32)
            v2i16 = Vec.make_type(2, fx.Int16)
            ops = []
            row_scales = []
            for mt in range_constexpr(m_tiles_16):
                row_base = (qo_start * num_q_heads + safe_rows[mt]) * (QK_HEAD_DIM * 2)
                amax_pair = None
                for ks in range_constexpr(QK_K_STEPS_128):
                    step_base = (
                        row_base + ks * 256 + qgrp * 64
                        if const_expr(ks < 4)
                        else row_base + 1024 + (qgrp & 1) * 64
                    )
                    words = []
                    for c in range_constexpr(4):
                        chunk = Vec(
                            buffer_ops.buffer_load(
                                q_rsrc,
                                (step_base + c * 16) >> 2,
                                vec_width=4,
                                dtype=fx.Int32,
                            )
                        )
                        words.extend([chunk[i] for i in range(4)])
                    p_ks = _bf16_pair_amax_bits(words)
                    if const_expr(ks == 0):
                        amax_pair = Vec.from_elements([p_ks], fx.Int32).bitcast(
                            fx.Int16
                        )
                    else:
                        cur_v = Vec.from_elements([p_ks], fx.Int32).bitcast(fx.Int16)
                        amax_pair = Vec(
                            mlir_arith.maxsi(
                                as_mlir_value(amax_pair), as_mlir_value(cur_v)
                            )
                        )
                pair_i32 = fx.Int32(amax_pair.bitcast(fx.Int32)[0])
                lo_b = pair_i32 & fx.Int32(0xFFFF)
                hi_b = (pair_i32 >> 16) & fx.Int32(0xFFFF)
                amax_b = _reduce4_max_i32((lo_b > hi_b).select(lo_b, hi_b))
                exp = (amax_b >> 7) - fx.Int32(8)
                exp = exp + ((amax_b & fx.Int32(0x7F)) > fx.Int32(0x60)).select(
                    fx.Int32(1), fx.Int32(0)
                )
                exp = (exp < fx.Int32(1)).select(fx.Int32(1), exp)
                exp = (amax_b == fx.Int32(0)).select(fx.Int32(127), exp)
                rscale = (exp << 23).bitcast(fx.Float32)
                row_scales.append(rscale)
                mt_ops = []
                for ks in range_constexpr(QK_K_STEPS_128):
                    step_base = (
                        row_base + ks * 256 + qgrp * 64
                        if const_expr(ks < 4)
                        else row_base + 1024 + (qgrp & 1) * 64
                    )
                    words = []
                    for c in range_constexpr(4):
                        chunk = Vec(
                            buffer_ops.buffer_load(
                                q_rsrc,
                                (step_base + c * 16) >> 2,
                                vec_width=4,
                                dtype=fx.Int32,
                            )
                        )
                        words.extend([chunk[i] for i in range(4)])
                    pwords = []
                    for d in range_constexpr(8):
                        dw = as_mlir_value(
                            Vec.from_elements([fx.Int32(0)], fx.Int32).bitcast(fx.Int16)
                        )
                        for sel in range_constexpr(2):
                            src = Vec.from_elements(
                                [fx.Int32(words[2 * d + sel])], fx.Int32
                            ).bitcast(fx.BFloat16)
                            dw = rocdl.cvt_scalef32_pk_fp8_bf16(
                                v2i16,
                                dw,
                                as_mlir_value(src),
                                as_mlir_value(rscale),
                                sel == 1,
                            )
                        pwords.append(Vec(dw).bitcast(fx.Int32)[0])
                    packed = Vec.from_elements(pwords, fx.Int32)
                    if const_expr(ks == 4):
                        packed = Vec.from_elements(
                            [
                                is_lo.select(packed[i], zero8[i])
                                for i in range_constexpr(8)
                            ],
                            fx.Int32,
                        )
                    if const_expr(ks < reg_q_steps):
                        mt_ops.append(packed)
                    else:
                        store_q_lds(ks, mt, packed)
                if const_expr(len(mt_ops) > 0 and agpr_q_count > 0):
                    n_pin = min(len(mt_ops), max(0, agpr_q_count - len(ops)))
                    if const_expr(n_pin > 0):
                        mt_ops = _pin(mt_ops[:n_pin], "a") + mt_ops[n_pin:]
                ops.extend(mt_ops)
            return ops, row_scales

        def prepare_q(qo_start, safe_rows):
            if const_expr(q_bf16):
                ops, rscales = load_q_bf16(qo_start, safe_rows)
                scales = [score_scale_log2e * rs for rs in rscales]
            else:
                ops = load_q_fp8(qo_start, safe_rows)
                scales = [score_scale_log2e for _ in range_constexpr(m_tiles_16)]
            return ops, scales

        def mfma16(a, b, c):
            return Vec(
                rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                    v4f32_ty,
                    [
                        as_mlir_value(a),
                        as_mlir_value(b),
                        as_mlir_value(c),
                        0,
                        0,
                        0,
                        as_mlir_value(fx.Int32(UNIT_E8M0_X4)),
                        0,
                        as_mlir_value(fx.Int32(UNIT_E8M0_X4)),
                    ],
                )
            )

        def mfma32(a, b, c, scale_b):
            return Vec(
                rocdl.mfma_scale_f32_32x32x64_f8f6f4(
                    v16f32_ty,
                    [
                        as_mlir_value(a),
                        as_mlir_value(b),
                        as_mlir_value(c),
                        0,
                        0,
                        0,
                        as_mlir_value(fx.Int32(UNIT_E8M0_X4)),
                        0,
                        as_mlir_value(scale_b),
                    ],
                )
            )

        def wait_lds_v8(operand, reads_after):
            return Vec(
                llvm.inline_asm(
                    T.vec(8, T.i32),
                    [as_mlir_value(operand)],
                    f"s_waitcnt lgkmcnt({reads_after})",
                    "=v,0",
                    has_side_effects=True,
                )
            )

        def load_k_step(base_tg, ks):
            b = (
                base_tg + ks * 2 * BLOCK_BYTES + k_cg_off
                if const_expr(ks < 4)
                else base_tg + 8 * BLOCK_BYTES + r16 * 64
            )
            res = llvm.inline_asm(
                ir.Type.parse("!llvm.struct<(vector<4xi32>, vector<4xi32>)>"),
                [as_mlir_value(b + k_c_in[0]), as_mlir_value(b + k_c_in[1])],
                "ds_read_b128 $0, $2\nds_read_b128 $1, $3",
                "=&v,=&v,v,v,~{memory}",
                has_side_effects=True,
            )
            k0 = Vec(llvm.extractvalue(v4i32_ty, res, [0]))
            k1 = Vec(llvm.extractvalue(v4i32_ty, res, [1]))
            return k0.shuffle(k1, list(range(8)))

        def compute_qk(slot_addr, q_ops, interleave=None, write_m_addr=None):
            base_tg = slot_addr + my_tg_offset
            scores = [fx.full(4, 0.0, fx.Float32) for _ in range_constexpr(m_tiles_16)]
            pending = [load_k_step(base_tg, ks) for ks in range_constexpr(QK_PREFETCH)]
            for ks in range_constexpr(QK_K_STEPS_128):
                cur_k = pending.pop(0)
                if const_expr(ks + QK_PREFETCH < QK_K_STEPS_128):
                    pending.append(load_k_step(base_tg, ks + QK_PREFETCH))
                if const_expr(ks < reg_q_steps):
                    cur_k = wait_lds_v8(cur_k, 2 * len(pending))
                    for mt in range_constexpr(m_tiles_16):
                        scores[mt] = mfma16(
                            cur_k, q_ops[mt * reg_q_steps + ks], scores[mt]
                        )
                        rocdl.sched_barrier(0)
                        if const_expr(interleave is not None):
                            next(interleave, None)
                            rocdl.sched_barrier(0)
                        if const_expr(
                            write_m_addr is not None and ks == QK_K_STEPS_128 - 1
                        ):
                            s_mt = scores[mt]
                            m01 = fx.Float32(s_mt[0]).maximumf(fx.Float32(s_mt[1]))
                            m23 = fx.Float32(s_mt[2]).maximumf(fx.Float32(s_mt[3]))
                            mw = _reduce4_max(m01.maximumf(m23))
                            if qgrp == fx.Int32(0):
                                lds_write_b32(
                                    write_m_addr + m_write_base + mt * 256,
                                    mw.bitcast(fx.Int32),
                                )
                            rocdl.sched_barrier(0)
                else:
                    q_pend = [load_q_lds(ks, 0)]
                    cur_k = wait_lds_v8(cur_k, 2 * len(pending) + 2)
                    for mt in range_constexpr(m_tiles_16):
                        cur_q = q_pend.pop(0)
                        if const_expr(mt + 1 < m_tiles_16):
                            q_pend.append(load_q_lds(ks, mt + 1))
                        cur_q = wait_lds_v8(cur_q, 2 * len(q_pend))
                        scores[mt] = mfma16(cur_k, cur_q, scores[mt])
                        rocdl.sched_barrier(0)
                        if const_expr(interleave is not None):
                            next(interleave, None)
                            rocdl.sched_barrier(0)
                        if const_expr(
                            write_m_addr is not None and ks == QK_K_STEPS_128 - 1
                        ):
                            s_mt = scores[mt]
                            m01 = fx.Float32(s_mt[0]).maximumf(fx.Float32(s_mt[1]))
                            m23 = fx.Float32(s_mt[2]).maximumf(fx.Float32(s_mt[3]))
                            mw = _reduce4_max(m01.maximumf(m23))
                            if qgrp == fx.Int32(0):
                                lds_write_b32(
                                    write_m_addr + m_write_base + mt * 256,
                                    mw.bitcast(fx.Int32),
                                )
                            rocdl.sched_barrier(0)
            if const_expr(interleave is not None):
                _drain(interleave)
            return scores

        def mask_scores(scores, tile_start, row_ends):
            neg_inf = fx.Float32(float("-inf"))
            out = []
            tok_base = tile_start + wave_id * TOKEN_GROUP + qgrp * 4
            for mt in range_constexpr(m_tiles_16):
                limit = row_ends[mt] - tok_base
                s_mt = scores[mt]
                out.append(
                    Vec.from_elements(
                        [
                            (fx.Int32(i) < limit).select(fx.Float32(s_mt[i]), neg_inf)
                            for i in range_constexpr(4)
                        ],
                        fx.Float32,
                    )
                )
            return out

        def mask_key_validity(scores, slot):
            neg_inf = fx.Float32(float("-inf"))
            v4 = lds_read_b128(
                valid_ring
                + slot * valid_slot_bytes
                + (wave_id * TOKEN_GROUP + qgrp * 4) * 4
            )
            out = []
            for mt in range_constexpr(m_tiles_16):
                s_mt = scores[mt]
                out.append(
                    Vec.from_elements(
                        [
                            (fx.Int32(v4[i]) != fx.Int32(0)).select(
                                fx.Float32(s_mt[i]), neg_inf
                            )
                            for i in range_constexpr(4)
                        ],
                        fx.Float32,
                    )
                )
            return out

        def write_local_max(scores, m_slot_addr):
            for mt in range_constexpr(m_tiles_16):
                s_mt = scores[mt]
                m01 = fx.Float32(s_mt[0]).maximumf(fx.Float32(s_mt[1]))
                m23 = fx.Float32(s_mt[2]).maximumf(fx.Float32(s_mt[3]))
                m_wave = _reduce4_max(m01.maximumf(m23))
                if qgrp == fx.Int32(0):
                    lds_write_b32(
                        m_slot_addr + m_write_base + mt * 256, m_wave.bitcast(fx.Int32)
                    )

        def load_v_chunk(slot_addr, local_dc):
            cg_off = (wave_id * 2 + (local_dc // 2)) * BLOCK_BYTES
            base_even = slot_addr + tr_lane_offsets[local_dc % 2] + cg_off
            base_odd = slot_addr + tr_lane_offsets[1 - (local_dc % 2)] + cg_off
            pair_ty = T.vec(2, T.i32)
            res = llvm.inline_asm(
                ir.Type.parse(
                    "!llvm.struct<(" + ", ".join(["vector<2xi32>"] * 4) + ")>"
                ),
                [as_mlir_value(base_even), as_mlir_value(base_odd)],
                f"ds_read_b64_tr_b8 $0, $4 offset:0\n"
                f"ds_read_b64_tr_b8 $1, $5 offset:512\n"
                f"ds_read_b64_tr_b8 $2, $4 offset:{TOKEN_GROUP_BYTES}\n"
                f"ds_read_b64_tr_b8 $3, $5 offset:{TOKEN_GROUP_BYTES + 512}",
                "=&v,=&v,=&v,=&v,v,v,~{memory}",
                has_side_effects=True,
            )
            ch = [
                Vec(llvm.extractvalue(pair_ty, res, [rp])) for rp in range_constexpr(4)
            ]
            v01 = ch[0].shuffle(ch[1], list(range(4)))
            v23 = ch[2].shuffle(ch[3], list(range(4)))
            return v01.shuffle(v23, list(range(8)))

        def wait_v_chunk(operand, reads_after):
            return Vec(
                llvm.inline_asm(
                    T.vec(8, T.i32),
                    [as_mlir_value(operand)],
                    f"s_waitcnt lgkmcnt({reads_after})",
                    "=v,0",
                    has_side_effects=True,
                )
            )

        def accumulate_pv(
            slot_addr, p_slot_addr, shifts, outs, interleave=None, pre_gather=None
        ):
            p_ops = []
            p_scales = []
            for mb in range_constexpr(m_blocks):
                p0 = lds_read_b128(p_slot_addr + p_read_base[0] + mb * 2048)
                p1 = lds_read_b128(p_slot_addr + p_read_base[1] + mb * 2048)
                p_ops.append(p0.shuffle(p1, list(range(8))))
                mt0 = mb * 2
                mt1 = min(mb * 2 + 1, m_tiles_16 - 1)
                sh = (l32 < fx.Int32(16)).select(shifts[mt0], shifts[mt1])
                p_scales.append(fx.Int32(sh.to(fx.Int32)) + 127)
            updated = list(outs)
            pending = [
                load_v_chunk(slot_addr, dc) for dc in range_constexpr(PV_PREFETCH)
            ]
            if const_expr(pre_gather is not None):
                pre_gather()
            for dc in range_constexpr(PV_LOCAL_DC):
                cur_v = pending.pop(0)
                if const_expr(dc + PV_PREFETCH < PV_LOCAL_DC):
                    pending.append(load_v_chunk(slot_addr, dc + PV_PREFETCH))
                cur_v = wait_v_chunk(cur_v, 4 * len(pending))
                for mb in range_constexpr(m_blocks):
                    idx = mb * PV_LOCAL_DC + dc
                    updated[idx] = mfma32(cur_v, p_ops[mb], updated[idx], p_scales[mb])
                    rocdl.sched_barrier(0)
                    if const_expr(interleave is not None):
                        next(interleave, None)
                        rocdl.sched_barrier(0)
            if const_expr(interleave is not None):
                _drain(interleave)
            return updated

        def gather_prologue(kv_start):
            issue_page_indices(kv_start, fx.Int32(0))
            issue_page_indices(kv_start + KV_TILE_TOKENS, fx.Int32(1))
            _wait_vmcnt_and_barrier(0)
            if const_expr(kv_stages == 4):
                issue_page_indices(kv_start + 2 * KV_TILE_TOKENS, fx.Int32(2))
                issue_my_kv(fx.Int32(0), read_my_page_index(fx.Int32(0)))
                issue_page_indices(kv_start + 3 * KV_TILE_TOKENS, fx.Int32(3))
                issue_my_kv(fx.Int32(1), read_my_page_index(fx.Int32(1)))
                _wait_vmcnt_and_barrier(COLS_PER_WAVE)
                issue_page_indices(kv_start + 4 * KV_TILE_TOKENS, fx.Int32(0))
                issue_my_kv(fx.Int32(2), read_my_page_index(fx.Int32(2)))
            else:
                issue_page_indices(kv_start + 2 * KV_TILE_TOKENS, fx.Int32(2))
                issue_my_kv(fx.Int32(0), read_my_page_index(fx.Int32(0)))
                _wait_vmcnt_and_barrier(0)
                issue_page_indices(kv_start + 3 * KV_TILE_TOKENS, fx.Int32(3))
                issue_my_kv(fx.Int32(1), read_my_page_index(fx.Int32(1)))

        def gather_next(tile, tile_start, slot):
            pi = read_my_page_index((tile + kv_lookahead) & (INDEX_STAGES - 1))
            issue_page_indices(
                tile_start + index_lookahead * KV_TILE_TOKENS,
                (tile + index_lookahead) & (INDEX_STAGES - 1),
            )
            issue_my_kv(kv_slot_after(slot, kv_lookahead), pi)

        def attend_tiles(
            kv_start, last_tile_start, row_ends, mask_from, q_ops, score_scales
        ):
            neg_inf = fx.Float32(float("-inf"))
            m = m_tiles_16
            sctx = types.SimpleNamespace(
                fm_fast=fm_fast, m_tiles_16=m, score_scales=score_scales
            )

            def read_m4s(m_addr):
                return [
                    lds_read_b128(m_addr + m_read_base + mt * 256).bitcast(fx.Float32)
                    for mt in range_constexpr(m)
                ]

            def compute_shifts(rm, rf):
                out = []
                for mt in range_constexpr(m):
                    has_sc = rm[mt] != neg_inf
                    sh = has_sc.select(
                        rm[mt] - rf[mt] - fx.Float32(P_BIAS_LOG2), fx.Float32(0.0)
                    )
                    out.append(
                        sh.maximumf(fx.Float32(-127.0)).minimumf(
                            fx.Float32(MAX_SHIFT_LOG2)
                        )
                    )
                return out

            def write_p(p_addr, p_words):
                for mt in range_constexpr(m):
                    lds_write_b32(p_addr + p_write_base + mt * 1024, p_words[mt])

            first = compute_qk(kv_slot_address(fx.Int32(0)), q_ops)
            if const_expr(mask_keys):
                first = mask_key_validity(first, fx.Int32(0))
            if kv_start + KV_TILE_TOKENS > mask_from:
                first = mask_scores(first, kv_start, row_ends)
            write_local_max(first, m_slot_address(fx.Int32(0)))
            _barrier()
            decided = []
            _drain(
                _global_max_stepper(
                    sctx,
                    read_m4s(m_slot_address(fx.Int32(0))),
                    [neg_inf for _ in range_constexpr(m)],
                    [neg_inf for _ in range_constexpr(m)],
                    decided,
                )
            )
            rm0, rf0 = decided
            rs0 = [fx.Float32(0.0) for _ in range_constexpr(m)]
            ot0 = [
                fx.full(16, 0.0, fx.Float32)
                for _ in range_constexpr(m_blocks * PV_LOCAL_DC)
            ]
            state = [fx.Int32(0), fx.Int32(0)] + rm0 + rf0 + rs0 + first + ot0
            o_rm, o_ref, o_rs, o_sc, o_out = 2, 2 + m, 2 + 2 * m, 2 + 3 * m, 2 + 4 * m
            vmcnt_qk = COLS_PER_WAVE if kv_stages == 4 else 0

            def pipeline_step(st, tile_start, do_mask):
                tile, slot = fx.Int32(st[0]), fx.Int32(st[1])
                rm = [fx.Float32(st[o_rm + i]) for i in range_constexpr(m)]
                rf = [fx.Float32(st[o_ref + i]) for i in range_constexpr(m)]
                rs = [fx.Float32(st[o_rs + i]) for i in range_constexpr(m)]
                sc = [Vec(st[o_sc + i]) for i in range_constexpr(m)]
                ot = [
                    Vec(st[o_out + i]) for i in range_constexpr(m_blocks * PV_LOCAL_DC)
                ]
                _wait_vmcnt(vmcnt_qk)
                p_par = tile & fx.Int32(1)
                nm_par = (tile + fx.Int32(1)) & fx.Int32(1)
                exp_out = []
                exp_gen = _exp_pack_stepper(sctx, sc, rm, rf, rs, exp_out)
                if const_expr(not do_mask and not mask_keys):
                    next_sc = compute_qk(
                        kv_slot_address(kv_slot_after(slot, 1)),
                        q_ops,
                        exp_gen,
                        write_m_addr=m_slot_address(nm_par),
                    )
                    rs, pw = exp_out
                    write_p(p_slot_address(p_par), pw)
                else:
                    next_slot = kv_slot_after(slot, 1)
                    next_sc = compute_qk(kv_slot_address(next_slot), q_ops, exp_gen)
                    rs, pw = exp_out
                    write_p(p_slot_address(p_par), pw)
                    if const_expr(mask_keys):
                        next_sc = mask_key_validity(next_sc, next_slot)
                    # Keep the trace-time guard separate from the device condition.
                    if const_expr(do_mask):  # noqa: SIM102
                        if tile_start + 2 * KV_TILE_TOKENS > mask_from:
                            next_sc = mask_scores(
                                next_sc, tile_start + KV_TILE_TOKENS, row_ends
                            )
                    write_local_max(next_sc, m_slot_address(nm_par))
                _barrier()
                m4s = read_m4s(m_slot_address(nm_par))
                dec = []
                ot = accumulate_pv(
                    kv_slot_address(slot),
                    p_slot_address(p_par),
                    compute_shifts(rm, rf),
                    ot,
                    _global_max_stepper(sctx, m4s, rm, rf, dec),
                    pre_gather=(
                        None
                        if const_expr(kv_stages == 2)
                        else (lambda: gather_next(tile, tile_start, slot))
                    ),
                )
                if const_expr(kv_stages == 2):
                    _barrier()
                    gather_next(tile, tile_start, slot)
                rm, rf = dec
                return (
                    [tile + fx.Int32(1), kv_slot_after(slot, 1)]
                    + rm
                    + rf
                    + rs
                    + next_sc
                    + ot
                )

            ue = mask_from - fx.Int32(2 * KV_TILE_TOKENS - 1)
            ue = (ue > last_tile_start).select(last_tile_start, ue)
            ue = (ue < kv_start).select(kv_start, ue)
            full_end = kv_start + (
                (ue - kv_start) // fx.Int32(KV_TILE_TOKENS)
            ) * fx.Int32(KV_TILE_TOKENS)
            for ts in range(kv_start, full_end, fx.Int32(KV_TILE_TOKENS)):
                state = pipeline_step(state, fx.Int32(ts), False)
            for ts in range(full_end, last_tile_start, fx.Int32(KV_TILE_TOKENS)):
                state = pipeline_step(state, fx.Int32(ts), True)

            lt, ls = fx.Int32(state[0]), fx.Int32(state[1])
            lp = lt & fx.Int32(1)
            lrm = [fx.Float32(state[o_rm + i]) for i in range_constexpr(m)]
            lrf = [fx.Float32(state[o_ref + i]) for i in range_constexpr(m)]
            lrs = [fx.Float32(state[o_rs + i]) for i in range_constexpr(m)]
            lsc = [Vec(state[o_sc + i]) for i in range_constexpr(m)]
            lot = [
                Vec(state[o_out + i]) for i in range_constexpr(m_blocks * PV_LOCAL_DC)
            ]
            exp_out = []
            _drain(_exp_pack_stepper(sctx, lsc, lrm, lrf, lrs, exp_out))
            frs, pw = exp_out
            write_p(p_slot_address(lp), pw)
            _wait_vmcnt_and_barrier(0)
            lot = accumulate_pv(
                kv_slot_address(ls), p_slot_address(lp), compute_shifts(lrm, lrf), lot
            )
            return lrf, frs, lot

        stage_base = (
            lds_addr0 + (kv_stages - 1) * KV_TILE_BYTES + wave_id * STAGE_BYTES_PER_WAVE
        )

        def finish_item(
            references, running_sums, outs, partial_qo_loc, qo_start, rows_in_item
        ):
            for mt in range_constexpr(m_tiles_16):
                sw = _reduce4_sum(running_sums[mt], fm_fast)
                if qgrp == fx.Int32(0):
                    lds_write_b32(
                        m_ring + m_write_base + mt * 256, sw.bitcast(fx.Int32)
                    )
                    if wave_id == fx.Int32(0):
                        lds_write_b32(
                            m_ring + m_slot_bytes + (mt * 16 + r16) * 4,
                            references[mt].bitcast(fx.Int32),
                        )
            _barrier()

            output_scales = []
            lses = []
            for mb in range_constexpr(m_blocks):
                row_mb = mb * 32 + l32
                s4 = lds_read_b128(m_ring + row_mb * 16).bitcast(fx.Float32)
                with fx.fastmath(fm_fast):
                    row_sum = (fx.Float32(s4[0]) + fx.Float32(s4[1])) + (
                        fx.Float32(s4[2]) + fx.Float32(s4[3])
                    )
                has_mass = row_sum > fx.Float32(0.0)
                output_scales.append(
                    has_mass.select(
                        fx.Float32(rocdl.rcp(T.f32, row_sum.ir_value())),
                        fx.Float32(0.0),
                    )
                    * kv_descale
                )
                ref = lds_read_b32(m_ring + m_slot_bytes + row_mb * 4).bitcast(
                    fx.Float32
                )
                lses.append(
                    has_mass.select(
                        (ref + fmath.log2(row_sum)) * fx.Float32(LN2),
                        fx.Float32(float("-inf")),
                    )
                )

            def store_output(rsrc, row_base, as_bf16):
                elem_bytes = 2 if as_bf16 else 4
                pitch = STAGE_COLUMNS * elem_bytes + 16
                lanes_per_row = STAGE_COLUMNS * elem_bytes // 16
                rows_per_store = WAVE_SIZE // lanes_per_row
                staging = stage_base + l32 * pitch + half * 4 * elem_bytes
                read_row = lane // lanes_per_row
                read_offset = read_row * pitch + (lane % lanes_per_row) * 16
                col_base = wave_id * (PV_LOCAL_DC * 32)
                for mb in range_constexpr(m_blocks):
                    oscale = output_scales[mb]
                    first_row = (row_base * num_q_heads + mb * 32) * V_HEAD_DIM
                    for chunk in range_constexpr(PV_LOCAL_DC // 2):
                        for c in range_constexpr(2):
                            dc = chunk * 2 + c
                            o_dc = outs[mb * PV_LOCAL_DC + dc]
                            for quad in range_constexpr(4):
                                vals = Vec.from_elements(
                                    [
                                        o_dc[quad * 4 + i] * oscale
                                        for i in range_constexpr(4)
                                    ],
                                    fx.Float32,
                                )
                                if const_expr(as_bf16):
                                    vals = vals.to(fx.BFloat16).bitcast(fx.Int32)
                                else:
                                    vals = vals.bitcast(fx.Int32)
                                fx.ptr_store(
                                    vals,
                                    lds_ptr(staging + (c * 32 + quad * 8) * elem_bytes),
                                )
                        for k in range_constexpr(32 // rows_per_store):
                            row = k * rows_per_store + read_row
                            data = lds_read_b128(
                                stage_base + read_offset + k * rows_per_store * pitch
                            )
                            buffer_ops.buffer_store(
                                data,
                                rsrc,
                                (
                                    first_row
                                    + row * V_HEAD_DIM
                                    + col_base
                                    + chunk * STAGE_COLUMNS
                                )
                                * elem_bytes
                                + (lane % lanes_per_row) * 16,
                                mask=mb * 32 + row < rows_in_item,
                                offset_is_bytes=True,
                            )
                        rocdl.sched_barrier(0)

            def store_lse(rsrc, row_base):
                if (wave_id == fx.Int32(0)) & (half == fx.Int32(0)):
                    for mb in range_constexpr(m_blocks):
                        row_mb = mb * 32 + l32
                        if row_mb < rows_in_item:
                            buffer_ops.buffer_store(
                                lses[mb], rsrc, row_base * num_q_heads + row_mb
                            )

            if partial_qo_loc >= fx.Int32(0):
                store_output(split_rsrc, partial_qo_loc, bool(split_bf16))
                store_lse(split_lse_rsrc, partial_qo_loc)
            else:
                store_output(final_rsrc, qo_start, True)
                if const_expr(write_final_lse):
                    store_lse(final_lse_rsrc, qo_start)
            _barrier()

        work_start = fx.Int32(rocdl.readfirstlane(T.i32, work_indptr[worker]))
        work_end = fx.Int32(rocdl.readfirstlane(T.i32, work_indptr[worker + 1]))

        for work_idx in range(work_start, work_end, fx.Int32(1)):
            work_row = fx.Int32(work_idx) * WORK_INFO_DWORDS
            info = [
                Vec(buf_load_scalar(work_info_rsrc, work_row + h * 4, dwords=4))
                for h in range_constexpr(2)
            ]
            partial_qo_loc = fx.Int32(info[0][1])
            qo_start = fx.Int32(info[0][2])
            qo_end = fx.Int32(info[0][3])
            kv_start = fx.Int32(info[1][0])
            kv_end = fx.Int32(info[1][1])
            kv_offset = fx.Int32(info[1][2])

            q_len = qo_end - qo_start
            rows = q_len * num_q_heads
            safe_rows = []
            row_ends = []
            mask_from = kv_end
            if const_expr(causal):
                most_hidden = q_len - 1 - kv_offset
                most_hidden = (most_hidden > fx.Int32(0)).select(
                    most_hidden, fx.Int32(0)
                )
                mask_from = kv_end - most_hidden
            for mt in range_constexpr(m_tiles_16):
                r = mt * 16 + r16
                sr = (r < rows).select(r, rows - 1)
                safe_rows.append(sr)
                if const_expr(causal):
                    qp = sr // num_q_heads
                    hid = q_len - 1 - qp - kv_offset
                    hid = (hid > fx.Int32(0)).select(hid, fx.Int32(0))
                    row_ends.append(kv_end - hid)
                else:
                    row_ends.append(kv_end)

            tokens = kv_end - kv_start
            tile_count = (tokens > fx.Int32(KV_TILE_TOKENS)).select(
                (tokens + KV_TILE_TOKENS - 1) // KV_TILE_TOKENS, fx.Int32(1)
            )
            last_tile_start = kv_start + (tile_count - 1) * KV_TILE_TOKENS

            q_ops, score_scales = prepare_q(qo_start, safe_rows)
            gather_prologue(kv_start)
            refs, rsums, outs = attend_tiles(
                kv_start, last_tile_start, row_ends, mask_from, q_ops, score_scales
            )
            finish_item(refs, rsums, outs, partial_qo_loc, qo_start, rows)

    kernel(
        ptr_r,
        ptr_lse,
        ptr_final,
        ptr_final_lse,
        ptr_q,
        ptr_kv,
        kv_page_indices,
        work_indptr,
        work_info_set,
        q_scale,
        kv_scale,
        softmax_scale,
        num_pages,
        num_page_indices,
        total_q,
        num_split_rows,
    ).launch(
        grid=(num_cus, 1, 1),
        block=(BLOCK_THREADS, 1, 1),
        stream=stream,
    )


@flyc.jit
def launch_mla_pagesize1_fp8_fp8_b2(
    ptr_r: fx.Pointer,
    ptr_lse: fx.Pointer,
    ptr_final: fx.Pointer,
    ptr_final_lse: fx.Pointer,
    ptr_q: fx.Pointer,
    ptr_kv: fx.Pointer,
    kv_page_indices: fx.Pointer,
    work_indptr: fx.Pointer,
    work_info_set: fx.Pointer,
    q_scale: fx.Pointer,
    kv_scale: fx.Pointer,
    softmax_scale: fx.Float32,
    num_pages: fx.Int32,
    num_page_indices: fx.Int32,
    total_q: fx.Int32,
    num_split_rows: fx.Int32,
    num_q_heads: fx.Constexpr[int],
    max_seqlen_q: fx.Constexpr[int],
    causal: fx.Constexpr[int],
    write_final_lse: fx.Constexpr[int],
    q_bf16: fx.Constexpr[int],
    num_cus: fx.Constexpr[int],
    stream: fx.Stream = _DEFAULT_STREAM,
    split_bf16: fx.Constexpr[int] = 0,
    mask_keys: fx.Constexpr[int] = 0,
    occ: fx.Constexpr[int] = 1,
):
    _launch_b2_impl(
        ptr_r,
        ptr_lse,
        ptr_final,
        ptr_final_lse,
        ptr_q,
        ptr_kv,
        kv_page_indices,
        work_indptr,
        work_info_set,
        q_scale,
        kv_scale,
        softmax_scale,
        num_pages,
        num_page_indices,
        total_q,
        num_split_rows,
        num_q_heads,
        max_seqlen_q,
        causal,
        write_final_lse,
        q_bf16,
        num_cus,
        stream,
        split_bf16,
        mask_keys,
        occ,
    )


launch_mla_pagesize1_fp8_fp8_b2.compile_hints = {
    "waves_per_eu": 1,
}


@flyc.jit
def launch_mla_pagesize1_fp8_fp8_b2_occ2(
    ptr_r: fx.Pointer,
    ptr_lse: fx.Pointer,
    ptr_final: fx.Pointer,
    ptr_final_lse: fx.Pointer,
    ptr_q: fx.Pointer,
    ptr_kv: fx.Pointer,
    kv_page_indices: fx.Pointer,
    work_indptr: fx.Pointer,
    work_info_set: fx.Pointer,
    q_scale: fx.Pointer,
    kv_scale: fx.Pointer,
    softmax_scale: fx.Float32,
    num_pages: fx.Int32,
    num_page_indices: fx.Int32,
    total_q: fx.Int32,
    num_split_rows: fx.Int32,
    num_q_heads: fx.Constexpr[int],
    max_seqlen_q: fx.Constexpr[int],
    causal: fx.Constexpr[int],
    write_final_lse: fx.Constexpr[int],
    q_bf16: fx.Constexpr[int],
    num_cus: fx.Constexpr[int],
    stream: fx.Stream = _DEFAULT_STREAM,
    split_bf16: fx.Constexpr[int] = 0,
    mask_keys: fx.Constexpr[int] = 0,
):
    """2-WG/CU (waves_per_eu=2, kv_stages=2, <=80 KB LDS) entry point for M<=32."""
    _launch_b2_impl(
        ptr_r,
        ptr_lse,
        ptr_final,
        ptr_final_lse,
        ptr_q,
        ptr_kv,
        kv_page_indices,
        work_indptr,
        work_info_set,
        q_scale,
        kv_scale,
        softmax_scale,
        num_pages,
        num_page_indices,
        total_q,
        num_split_rows,
        num_q_heads,
        max_seqlen_q,
        causal,
        write_final_lse,
        q_bf16,
        num_cus,
        stream,
        split_bf16,
        mask_keys,
        2,
    )


launch_mla_pagesize1_fp8_fp8_b2_occ2.compile_hints = {
    "waves_per_eu": 2,
}
