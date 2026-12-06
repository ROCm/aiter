# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors

"""CUDA-graph-safe GPU even work planner and zero-LDS BF16/FP32 split-reduce
for gfx950 FlyDSL MLA verify/decode."""

import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as as_mlir_value

from .. import buffer_ops
from ..tensor_shim import _run_compiled, ptr_arg, ptr_rsrc
from .mla_pagesize1_fp8_fp8 import V_HEAD_DIM, launch_mla_pagesize1_fp8_fp8

WAVE_SIZE = 64
PLAN_THREADS = 256
WORK_INFO_DWORDS = 8
LOG2E = math.log2(math.e)
_DEFAULT_STREAM = fx.Stream(None)


def _asm(text, operands=(), constraints=""):
    llvm.inline_asm(
        None,
        [as_mlir_value(x) for x in operands],
        text,
        constraints,
        has_side_effects=True,
    )


def _barrier():
    _asm("s_waitcnt lgkmcnt(0)\ns_barrier", (), "~{memory}")


def _wave_xor_f32(val, xor_mask):
    lane = fx.Int32(fx.thread_idx.x) & fx.Int32(WAVE_SIZE - 1)
    addr = (lane ^ fx.Int32(xor_mask)) << 2
    return fx.Float32(
        llvm.inline_asm(
            T.f32,
            [as_mlir_value(addr), as_mlir_value(val)],
            "ds_bpermute_b32 $0, $1, $2\ns_waitcnt lgkmcnt(0)",
            "=v,v,v",
            has_side_effects=True,
        )
    )


def _wave_max_f32(val):
    x = val
    for mask in (32, 16, 8, 4, 2, 1):
        x = x.maximumf(_wave_xor_f32(x, mask))
    return x


def _wave_sum_f32(val, fm_fast):
    x = val
    with fx.fastmath(fm_fast):
        for mask in (32, 16, 8, 4, 2, 1):
            x = x + _wave_xor_f32(x, mask)
    return x


def _readlane_f32(val, lane_sgpr):
    return fx.Float32(
        llvm.inline_asm(
            T.f32,
            [as_mlir_value(val), as_mlir_value(lane_sgpr)],
            "v_readlane_b32 $0, $1, $2",
            "=s,v,s",
            has_side_effects=True,
        )
    )


def _readlane_i32(val, lane_sgpr):
    return fx.Int32(
        llvm.inline_asm(
            T.i32,
            [as_mlir_value(val), as_mlir_value(lane_sgpr)],
            "v_readlane_b32 $0, $1, $2",
            "=s,v,s",
            has_side_effects=True,
        )
    )


@flyc.jit
def launch_even_work_plan(
    kv_indptr: fx.Pointer,
    work_indptr: fx.Pointer,
    work_info_set: fx.Pointer,
    reduce_indptr: fx.Pointer,
    reduce_final_map: fx.Pointer,
    reduce_partial_map: fx.Pointer,
    bs: fx.Int32,
    qlen: fx.Constexpr[int],
    num_cus: fx.Constexpr[int],
    min_chunk: fx.Constexpr[int] = 256,
    block_n: fx.Constexpr[int] = 64,
    stream: fx.Stream = _DEFAULT_STREAM,
):
    """CUDA-graph-safe GPU even work planner (1 WG of 256 threads)."""
    assert num_cus <= PLAN_THREADS
    stride_arr = (PLAN_THREADS + 1) * 4
    lds_bytes = 6 * stride_arr

    @flyc.kernel(known_block_size=[PLAN_THREADS, 1, 1])
    def kernel(
        kv_indptr: fx.Pointer,
        work_indptr: fx.Pointer,
        work_info_set: fx.Pointer,
        reduce_indptr: fx.Pointer,
        reduce_final_map: fx.Pointer,
        reduce_partial_map: fx.Pointer,
        bs: fx.Int32,
    ):
        arena = fx.SharedAllocator(static=False)
        arena.allocate(lds_bytes)
        lds0 = fx.Int32(fx.ptrtoint(arena.base_ptr))
        lds_i32_ty = fx.PointerType.get(
            elem_ty=fx.Int32.ir_type,
            address_space=fx.AddressSpace.Shared,
            alignment=4,
        )

        def s_ld(arr, idx):
            return fx.Int32(
                fx.ptr_load(
                    fx.inttoptr(lds_i32_ty, lds0 + arr * stride_arr + idx * 4),
                    result_type=T.i32,
                )
            )

        def s_st(arr, idx, val):
            fx.ptr_store(
                fx.Int32(val),
                fx.inttoptr(lds_i32_ty, lds0 + arr * stride_arr + idx * 4),
            )

        tid = fx.Int32(fx.thread_idx.x)
        kv_rsrc = ptr_rsrc(kv_indptr)
        wi_rsrc = ptr_rsrc(work_indptr)
        winfo_rsrc = ptr_rsrc(work_info_set)
        ri_rsrc = ptr_rsrc(reduce_indptr)
        rf_rsrc = ptr_rsrc(reduce_final_map)
        rp_rsrc = ptr_rsrc(reduce_partial_map)

        safe_bs = (bs > fx.Int32(0)).select(bs, fx.Int32(1))
        nsplit = fx.Int32(num_cus) // safe_bs
        nsplit = (nsplit < fx.Int32(1)).select(fx.Int32(1), nsplit)
        nsplit = (nsplit > fx.Int32(256)).select(fx.Int32(256), nsplit)

        if tid < bs:
            b0 = fx.Int32(
                buffer_ops.buffer_load(kv_rsrc, tid, vec_width=1, dtype=fx.Int32)
            )
            b1 = fx.Int32(
                buffer_ops.buffer_load(
                    kv_rsrc, tid + fx.Int32(1), vec_width=1, dtype=fx.Int32
                )
            )
            L = b1 - b0
            per = (L + nsplit - fx.Int32(1)) // nsplit
            per = ((per + fx.Int32(block_n - 1)) // fx.Int32(block_n)) * fx.Int32(
                block_n
            )
            ch = (per > fx.Int32(min_chunk)).select(per, fx.Int32(min_chunk))
            na = (L > fx.Int32(0)).select((L + ch - fx.Int32(1)) // ch, fx.Int32(1))
            na = (na > nsplit).select(nsplit, na)
            s_st(0, tid, b0)
            s_st(1, tid, L)
            s_st(2, tid, ch)
            s_st(3, tid, na)
        _barrier()

        if tid == fx.Int32(0):
            wp = fx.Int32(0)
            rp = fx.Int32(0)
            s_st(4, fx.Int32(0), wp)
            s_st(5, fx.Int32(0), rp)
            for b in range(fx.Int32(0), bs, fx.Int32(1)):
                na = s_ld(3, b)
                wp = wp + na
                rp = rp + (na > fx.Int32(1)).select(na, fx.Int32(0))
                s_st(4, b + fx.Int32(1), wp)
                s_st(5, b + fx.Int32(1), rp)
        _barrier()

        total_works = s_ld(4, bs)
        if tid <= bs:
            buffer_ops.buffer_store(s_ld(5, tid), ri_rsrc, tid)
        if tid < bs:
            buffer_ops.buffer_store(tid * fx.Int32(qlen), rf_rsrc, tid * fx.Int32(2))
            buffer_ops.buffer_store(
                (tid + fx.Int32(1)) * fx.Int32(qlen),
                rf_rsrc,
                tid * fx.Int32(2) + fx.Int32(1),
            )
        if tid <= fx.Int32(num_cus):
            buffer_ops.buffer_store(
                (tid < total_works).select(tid, total_works), wi_rsrc, tid
            )
        if tid == fx.Int32(0):
            buffer_ops.buffer_store(total_works, wi_rsrc, fx.Int32(num_cus))

        if tid < total_works:
            lo = fx.Int32(0)
            hi = bs - fx.Int32(1)
            for _ in range_constexpr(8):
                mid = (lo + hi + fx.Int32(1)) >> 1
                ge = s_ld(4, mid) <= tid
                lo = ge.select(mid, lo)
                hi = ge.select(hi, mid - fx.Int32(1))
            b = lo
            wp_b = s_ld(4, b)
            rp_b = s_ld(5, b)
            b0 = s_ld(0, b)
            L = s_ld(1, b)
            ch = s_ld(2, b)
            na = s_ld(3, b)
            s = tid - wp_b
            ks = b0 + s * ch
            ke_raw = ks + ch
            kend = b0 + L
            ke = (ke_raw < kend).select(ke_raw, kend)
            koff = kend - ke
            is_split = na > fx.Int32(1)
            ploc = is_split.select((rp_b + s) * fx.Int32(qlen), fx.Int32(-1))
            w0 = Vec.from_elements(
                [b, ploc, b * fx.Int32(qlen), (b + fx.Int32(1)) * fx.Int32(qlen)],
                fx.Int32,
            )
            w1 = Vec.from_elements([ks, ke, koff, fx.Int32(0)], fx.Int32)
            buffer_ops.buffer_store(w0, winfo_rsrc, tid * fx.Int32(WORK_INFO_DWORDS))
            buffer_ops.buffer_store(
                w1, winfo_rsrc, tid * fx.Int32(WORK_INFO_DWORDS) + fx.Int32(4)
            )
            if is_split:
                buffer_ops.buffer_store(ploc, rp_rsrc, rp_b + s)

    kernel(
        kv_indptr,
        work_indptr,
        work_info_set,
        reduce_indptr,
        reduce_final_map,
        reduce_partial_map,
        bs,
    ).launch(grid=(1, 1, 1), block=(PLAN_THREADS, 1, 1), stream=stream)


@flyc.jit
def launch_mla_reduce_bf16(
    partial_out: fx.Pointer,
    partial_lse: fx.Pointer,
    reduce_indptr: fx.Pointer,
    reduce_final_map: fx.Pointer,
    reduce_partial_map: fx.Pointer,
    final_out: fx.Pointer,
    bs: fx.Int32,
    num_split_rows: fx.Int32,
    total_q: fx.Int32,
    num_q_heads: fx.Constexpr[int],
    qlen: fx.Constexpr[int],
    d_chunks: fx.Constexpr[int],
    split_bf16: fx.Constexpr[int],
    max_splits_cap: fx.Constexpr[int] = 256,
    stream: fx.Stream = _DEFAULT_STREAM,
):
    """Zero-LDS, zero-barrier single-wave-per-chunk split-KV MLA reduce."""
    rows = num_q_heads * qlen
    assert V_HEAD_DIM % (WAVE_SIZE * d_chunks) == 0
    vec = V_HEAD_DIM // (WAVE_SIZE * d_chunks)
    assert vec in (2, 4, 8)
    split_waves = 4 if max_splits_cap > WAVE_SIZE else 1
    block_threads = split_waves * WAVE_SIZE
    lds_wave_stride = (2 + WAVE_SIZE * vec) * 4
    lds_bytes = split_waves * lds_wave_stride if split_waves > 1 else 0

    @flyc.kernel(known_block_size=[block_threads, 1, 1])
    def kernel(
        partial_out: fx.Pointer,
        partial_lse: fx.Pointer,
        reduce_indptr: fx.Pointer,
        reduce_final_map: fx.Pointer,
        reduce_partial_map: fx.Pointer,
        final_out: fx.Pointer,
        bs: fx.Int32,
        num_split_rows: fx.Int32,
        total_q: fx.Int32,
    ):
        fm_fast = (
            fx.FastMathFlags.nnan
            | fx.FastMathFlags.nsz
            | fx.FastMathFlags.arcp
            | fx.FastMathFlags.contract
            | fx.FastMathFlags.afn
            | fx.FastMathFlags.reassoc
        )
        b = fx.Int32(fx.block_idx.x)
        r = fx.Int32(fx.block_idx.y)
        dc = fx.Int32(fx.block_idx.z)
        tid = fx.Int32(fx.thread_idx.x)
        wave_id = (
            fx.Int32(rocdl.readfirstlane(T.i32, (tid >> 6).ir_value()))
            if const_expr(split_waves > 1)
            else fx.Int32(0)
        )
        lane = tid & fx.Int32(WAVE_SIZE - 1)
        q_pos = r // fx.Int32(num_q_heads)
        head = r - q_pos * fx.Int32(num_q_heads)

        if const_expr(split_waves > 1):
            arena = fx.SharedAllocator(static=False)
            arena.allocate(lds_bytes)
            lds0 = fx.Int32(fx.ptrtoint(arena.base_ptr))
            lds_f32_ty = fx.PointerType.get(
                elem_ty=fx.Float32.ir_type,
                address_space=fx.AddressSpace.Shared,
                alignment=4,
            )

            def sf_ld(w, idx):
                return fx.Float32(
                    fx.ptr_load(
                        fx.inttoptr(lds_f32_ty, lds0 + w * lds_wave_stride + idx * 4),
                        result_type=T.f32,
                    )
                )

            def sf_st(w, idx, val):
                fx.ptr_store(
                    fx.Float32(val),
                    fx.inttoptr(lds_f32_ty, lds0 + w * lds_wave_stride + idx * 4),
                )

        ri_rsrc = ptr_rsrc(reduce_indptr)
        rf_rsrc = ptr_rsrc(reduce_final_map)
        rp_rsrc = ptr_rsrc(reduce_partial_map)
        p_elem_bytes = 2 if split_bf16 else 4
        po_rsrc = ptr_rsrc(
            partial_out,
            num_records_bytes=fx.Int64(num_split_rows)
            * (num_q_heads * V_HEAD_DIM * p_elem_bytes),
        )
        pl_rsrc = ptr_rsrc(
            partial_lse,
            num_records_bytes=fx.Int64(num_split_rows) * (num_q_heads * 4),
        )
        fo_rsrc = ptr_rsrc(
            final_out,
            num_records_bytes=fx.Int64(total_q) * (num_q_heads * V_HEAD_DIM * 2),
        )

        r_start = fx.Int32(
            rocdl.readfirstlane(
                T.i32,
                as_mlir_value(
                    buffer_ops.buffer_load(ri_rsrc, b, vec_width=1, dtype=fx.Int32)
                ),
            )
        )
        r_end = fx.Int32(
            rocdl.readfirstlane(
                T.i32,
                as_mlir_value(
                    buffer_ops.buffer_load(
                        ri_rsrc, b + fx.Int32(1), vec_width=1, dtype=fx.Int32
                    )
                ),
            )
        )
        n_splits = r_end - r_start
        if n_splits > fx.Int32(1):
            q_start = fx.Int32(
                rocdl.readfirstlane(
                    T.i32,
                    as_mlir_value(
                        buffer_ops.buffer_load(
                            rf_rsrc, b * fx.Int32(2), vec_width=1, dtype=fx.Int32
                        )
                    ),
                )
            )
            q_end = fx.Int32(
                rocdl.readfirstlane(
                    T.i32,
                    as_mlir_value(
                        buffer_ops.buffer_load(
                            rf_rsrc,
                            b * fx.Int32(2) + fx.Int32(1),
                            vec_width=1,
                            dtype=fx.Int32,
                        )
                    ),
                )
            )
            if q_pos < q_end - q_start:
                neg_inf = fx.Float32(float("-inf"))
                base_s = wave_id * fx.Int32(WAVE_SIZE)
                s = base_s + lane
                valid = s < n_splits
                pm_k = valid.select(
                    fx.Int32(
                        buffer_ops.buffer_load(
                            rp_rsrc, r_start + s, vec_width=1, dtype=fx.Int32
                        )
                    ),
                    fx.Int32(0),
                )
                lse_idx = (pm_k + q_pos) * fx.Int32(num_q_heads) + head
                lse_v = valid.select(
                    fx.Float32(
                        buffer_ops.buffer_load(
                            pl_rsrc, lse_idx, vec_width=1, dtype=fx.Float32
                        )
                    ),
                    neg_inf,
                )
                m_max = _wave_max_f32(lse_v)
                m_safe = (m_max != neg_inf).select(m_max, fx.Float32(0.0))
                with fx.fastmath(fm_fast):
                    w_k = valid.select(
                        fx.Float32(
                            rocdl.exp2(
                                T.f32,
                                ((lse_v - m_safe) * fx.Float32(LOG2E)).ir_value(),
                            )
                        ),
                        fx.Float32(0.0),
                    )
                wsum = _wave_sum_f32(w_k, fm_fast)

                d_off_elems = dc * fx.Int32(WAVE_SIZE * vec) + lane * fx.Int32(vec)
                acc = [fx.Float32(0.0) for _ in range_constexpr(vec)]

                def load_split(p_row_s):
                    base_elem = (
                        (p_row_s + q_pos) * fx.Int32(num_q_heads) + head
                    ) * fx.Int32(V_HEAD_DIM) + d_off_elems
                    if const_expr(split_bf16):
                        n_words = vec // 2
                        return buffer_ops.buffer_load(
                            po_rsrc, base_elem >> 1, vec_width=n_words, dtype=fx.Int32
                        )
                    elif const_expr(vec <= 4):
                        return Vec(
                            buffer_ops.buffer_load(
                                po_rsrc, base_elem, vec_width=vec, dtype=fx.Float32
                            )
                        )
                    else:
                        r0 = Vec(
                            buffer_ops.buffer_load(
                                po_rsrc, base_elem, vec_width=4, dtype=fx.Float32
                            )
                        )
                        r1 = Vec(
                            buffer_ops.buffer_load(
                                po_rsrc,
                                base_elem + fx.Int32(4),
                                vec_width=4,
                                dtype=fx.Float32,
                            )
                        )
                        return (r0, r1)

                def fma_split(raw, w_s, cur_acc):
                    if const_expr(split_bf16):
                        n_words = vec // 2
                        new_acc = []
                        with fx.fastmath(fm_fast):
                            for wi in range_constexpr(n_words):
                                wd = (
                                    fx.Int32(Vec(raw)[wi])
                                    if const_expr(n_words > 1)
                                    else fx.Int32(raw)
                                )
                                f_lo = (wd << 16).bitcast(fx.Float32)
                                f_hi = (wd & fx.Int32(-65536)).bitcast(fx.Float32)
                                new_acc.append(cur_acc[2 * wi] + f_lo * w_s)
                                new_acc.append(cur_acc[2 * wi + 1] + f_hi * w_s)
                        return new_acc
                    elif const_expr(vec <= 4):
                        with fx.fastmath(fm_fast):
                            return [
                                cur_acc[i] + fx.Float32(raw[i]) * w_s
                                for i in range_constexpr(vec)
                            ]
                    else:
                        r0, r1 = raw
                        with fx.fastmath(fm_fast):
                            return [
                                cur_acc[i] + fx.Float32(r0[i]) * w_s
                                for i in range_constexpr(4)
                            ] + [
                                cur_acc[4 + i] + fx.Float32(r1[i]) * w_s
                                for i in range_constexpr(4)
                            ]

                rem = n_splits - base_s
                pass_n = (rem > fx.Int32(WAVE_SIZE)).select(fx.Int32(WAVE_SIZE), rem)
                pass_n = (pass_n > fx.Int32(0)).select(pass_n, fx.Int32(0))
                n4 = pass_n & fx.Int32(-4)
                for s_in in range(fx.Int32(0), n4, fx.Int32(4)):
                    s0 = fx.Int32(rocdl.readfirstlane(T.i32, as_mlir_value(s_in)))
                    p_rows = [
                        _readlane_i32(pm_k, s0 + fx.Int32(u))
                        for u in range_constexpr(4)
                    ]
                    ws = [
                        _readlane_f32(w_k, s0 + fx.Int32(u)) for u in range_constexpr(4)
                    ]
                    raws = [load_split(p_rows[u]) for u in range_constexpr(4)]
                    for u in range_constexpr(4):
                        acc = fma_split(raws[u], ws[u], acc)
                for s_in in range(n4, pass_n, fx.Int32(1)):
                    s_sgpr = fx.Int32(rocdl.readfirstlane(T.i32, as_mlir_value(s_in)))
                    p_row_s = _readlane_i32(pm_k, s_sgpr)
                    w_s = _readlane_f32(w_k, s_sgpr)
                    acc = fma_split(load_split(p_row_s), w_s, acc)

                if const_expr(split_waves > 1):
                    if lane == fx.Int32(0):
                        sf_st(wave_id, fx.Int32(0), m_max)
                        sf_st(wave_id, fx.Int32(1), wsum)
                    for vi in range_constexpr(vec):
                        sf_st(
                            wave_id,
                            fx.Int32(2) + lane * fx.Int32(vec) + fx.Int32(vi),
                            acc[vi],
                        )
                    _barrier()
                    if wave_id == fx.Int32(0):
                        ms = [
                            sf_ld(fx.Int32(w), fx.Int32(0))
                            for w in range_constexpr(split_waves)
                        ]
                        ws_all = [
                            sf_ld(fx.Int32(w), fx.Int32(1))
                            for w in range_constexpr(split_waves)
                        ]
                        gm = ms[0]
                        for w in range_constexpr(1, split_waves):
                            gm = gm.maximumf(ms[w])
                        gm_safe = (gm != neg_inf).select(gm, fx.Float32(0.0))
                        tot_wsum = fx.Float32(0.0)
                        tot_acc = [fx.Float32(0.0) for _ in range_constexpr(vec)]
                        with fx.fastmath(fm_fast):
                            for w in range_constexpr(split_waves):
                                sc = (ms[w] != neg_inf).select(
                                    fx.Float32(
                                        rocdl.exp2(
                                            T.f32,
                                            (
                                                (ms[w] - gm_safe) * fx.Float32(LOG2E)
                                            ).ir_value(),
                                        )
                                    ),
                                    fx.Float32(0.0),
                                )
                                tot_wsum = tot_wsum + ws_all[w] * sc
                                for vi in range_constexpr(vec):
                                    av = sf_ld(
                                        fx.Int32(w),
                                        fx.Int32(2)
                                        + lane * fx.Int32(vec)
                                        + fx.Int32(vi),
                                    )
                                    tot_acc[vi] = tot_acc[vi] + av * sc
                        has_mass = tot_wsum > fx.Float32(0.0)
                        inv_wsum = has_mass.select(
                            fx.Float32(rocdl.rcp(T.f32, tot_wsum.ir_value())),
                            fx.Float32(0.0),
                        )
                        out_words = (
                            Vec.from_elements(
                                [tot_acc[i] * inv_wsum for i in range_constexpr(vec)],
                                fx.Float32,
                            )
                            .to(fx.BFloat16)
                            .bitcast(fx.Int32)
                        )
                        out_store = (
                            fx.Int32(out_words[0])
                            if const_expr(vec == 2)
                            else out_words
                        )
                        out_elem = (
                            (q_start + q_pos) * fx.Int32(num_q_heads) + head
                        ) * fx.Int32(V_HEAD_DIM) + d_off_elems
                        buffer_ops.buffer_store(out_store, fo_rsrc, out_elem >> 1)
                else:
                    has_mass = wsum > fx.Float32(0.0)
                    inv_wsum = has_mass.select(
                        fx.Float32(rocdl.rcp(T.f32, wsum.ir_value())), fx.Float32(0.0)
                    )
                    out_words = (
                        Vec.from_elements(
                            [acc[i] * inv_wsum for i in range_constexpr(vec)],
                            fx.Float32,
                        )
                        .to(fx.BFloat16)
                        .bitcast(fx.Int32)
                    )
                    out_store = (
                        fx.Int32(out_words[0]) if const_expr(vec == 2) else out_words
                    )
                    out_elem = (
                        (q_start + q_pos) * fx.Int32(num_q_heads) + head
                    ) * fx.Int32(V_HEAD_DIM) + d_off_elems
                    buffer_ops.buffer_store(out_store, fo_rsrc, out_elem >> 1)

    kernel(
        partial_out,
        partial_lse,
        reduce_indptr,
        reduce_final_map,
        reduce_partial_map,
        final_out,
        bs,
        num_split_rows,
        total_q,
    ).launch(grid=(bs, rows, d_chunks), block=(block_threads, 1, 1), stream=stream)


launch_mla_reduce_bf16.compile_hints = {"waves_per_eu": 4}


def mla_verify_flydsl_bf16(
    q: torch.Tensor,
    kv_buffer: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    sm_scale: float,
    kv_scale: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    qlen: int = 8,
    num_cus: int = 256,
    min_chunk: int = 256,
    split_bf16: bool = True,
    causal: bool = True,
    workspace: dict | None = None,
) -> torch.Tensor:
    """End-to-end CUDA-graph-safe FlyDSL 3+1 MLA verify with GPU even planner,
    BF16 partials, and zero-LDS FlyDSL reduce."""
    dev = q.device
    total_q, nhead, _ = q.shape
    assert total_q % qlen == 0
    bs = total_q // qlen
    if out is None:
        out = torch.empty(
            (total_q, nhead, V_HEAD_DIM), dtype=torch.bfloat16, device=dev
        )
    split_rows = num_cus * qlen
    p_dtype = torch.bfloat16 if split_bf16 else torch.float32
    if workspace is None:
        workspace = {}
    if workspace.get("key") != (bs, nhead, qlen, num_cus, p_dtype, dev):
        workspace.clear()
        workspace["key"] = (bs, nhead, qlen, num_cus, p_dtype, dev)
        workspace["windptr"] = torch.empty(num_cus + 1, dtype=torch.int32, device=dev)
        workspace["winfo"] = torch.empty(
            (num_cus, WORK_INFO_DWORDS), dtype=torch.int32, device=dev
        )
        workspace["rindptr"] = torch.empty(bs + 1, dtype=torch.int32, device=dev)
        workspace["rfinal"] = torch.empty((bs, 2), dtype=torch.int32, device=dev)
        workspace["rpartial"] = torch.empty(num_cus, dtype=torch.int32, device=dev)
        workspace["po"] = torch.empty(
            (split_rows, nhead, V_HEAD_DIM), dtype=p_dtype, device=dev
        )
        workspace["plse"] = torch.empty(
            (split_rows, nhead), dtype=torch.float32, device=dev
        )

    stream = torch.cuda.current_stream(dev)
    _run_compiled(
        launch_even_work_plan,
        ptr_arg(kv_indptr, fx.Int32),
        ptr_arg(workspace["windptr"], fx.Int32),
        ptr_arg(workspace["winfo"], fx.Int32),
        ptr_arg(workspace["rindptr"], fx.Int32),
        ptr_arg(workspace["rfinal"], fx.Int32),
        ptr_arg(workspace["rpartial"], fx.Int32),
        bs,
        qlen,
        num_cus,
        min_chunk,
        64,
        stream,
        specialization_key=(qlen, num_cus, min_chunk, 64),
    )

    p_fx = fx.BFloat16 if split_bf16 else fx.Float32
    q_bf16 = 1 if q.dtype == torch.bfloat16 else 0
    _run_compiled(
        launch_mla_pagesize1_fp8_fp8,
        ptr_arg(workspace["po"], p_fx),
        ptr_arg(workspace["plse"], fx.Float32),
        ptr_arg(out, fx.BFloat16),
        flyc.from_c_void_p(fx.Float32, 0),
        ptr_arg(q, fx.Int8),
        ptr_arg(kv_buffer, fx.Int8),
        ptr_arg(kv_indices, fx.Int32),
        ptr_arg(workspace["windptr"], fx.Int32),
        ptr_arg(workspace["winfo"], fx.Int32),
        flyc.from_c_void_p(fx.Float32, 0),
        ptr_arg(kv_scale, fx.Float32),
        float(sm_scale),
        kv_buffer.size(0),
        kv_indices.numel(),
        total_q,
        split_rows,
        nhead,
        qlen,
        int(causal),
        0,
        q_bf16,
        num_cus,
        stream,
        int(split_bf16),
        specialization_key=(
            nhead,
            qlen,
            int(causal),
            0,
            q_bf16,
            num_cus,
            int(split_bf16),
        ),
    )

    d_chunks = 4 if bs <= 4 else 2
    max_splits_cap = 256 if bs <= 2 else (64 if bs <= 16 else 32)
    _run_compiled(
        launch_mla_reduce_bf16,
        ptr_arg(workspace["po"], p_fx),
        ptr_arg(workspace["plse"], fx.Float32),
        ptr_arg(workspace["rindptr"], fx.Int32),
        ptr_arg(workspace["rfinal"], fx.Int32),
        ptr_arg(workspace["rpartial"], fx.Int32),
        ptr_arg(out, fx.BFloat16),
        bs,
        split_rows,
        total_q,
        nhead,
        qlen,
        d_chunks,
        int(split_bf16),
        max_splits_cap,
        stream,
        specialization_key=(nhead, qlen, d_chunks, int(split_bf16), max_splits_cap),
    )
    return out
