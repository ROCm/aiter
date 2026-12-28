# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.aot.flydsl.aot_launch import aot_factory
from aiter.jit.utils.chip_info import get_cu_num
from aiter.ops.flydsl.kernels.mxfp4_gemm_common import (
    _global_f32_at,
    global_typed_ptr,
    lds_typed_ptr,
    lds_vec_load,
)

from ..moe_mxfp4_qrow import _few_rows, _single_row
from .utils import (
    _e8m0_byte_to_f32,
    _fp8_kperm_dwords,
    _global_i32_at,
    _mma_bf16,
    _mma_fp8,
    _mxfp4_subtile,
    _raw,
    _udiv,
    _umod,
    make_a_loader,
    make_b_loader,
    rows_in_tile,
    xcd_tile_map,
)

# Fallback CU count; caps the persistent gemm2 grid so high-expert launches (E896) do
# not over-launch ~max_m_blocks empty CTAs.
DEFAULT_NUM_CU = 256


# @flyc.jit is LOAD-BEARING: it AST-rewrites ``if token_id < i32_M`` into an scf.if.
# Without it the guard runs as a plain Python if (dropped at trace), so the atomic-fadd
# scatter fires on padded/OOB rows -- ~13x s2 regression (39us -> ~490us at E896).
@flyc.jit
def _atomic_bf16_epilog(
    lds_acc_base_i32,
    accm,
    arg_out,
    arg_stids,
    arg_sweights,
    m_row,
    n_block_idx,
    wave,
    lane,
    i32_M,
    BM,
    N_OUT,
    BN,
    is_gfx942=False,
    dense=False,
):
    # dense (the shared-expert prologue): row m_row + r is the token and the weight is
    # 1.0. The sorted ids and weights are not read.
    _kMChunks = BM // 16
    M_REPS = BM // 8
    # 4 waves split the BN(=TILE_N) tile (generic over BN, e.g. int4 tile_n=128).
    _n_per_wave = BN // 4
    num_acc_n = _n_per_wave // 16
    _s_count = BN // 64  # each s-iter covers 64 cols (32 lanes x vec2)
    lane_div_16 = lane // fx.Int32(16)
    lane_mod_16 = lane % fx.Int32(16)
    lds_base_fptr = lds_typed_ptr(lds_acc_base_i32, T.f32)

    tx_i32 = fx.Int32(gpu.thread_id("x"))
    m_lane = tx_i32 // 32
    n_lane = tx_i32 % 32
    col_start = n_lane * 2

    def _flat_buffer(arg, elem_ty, align):
        ptr = global_typed_ptr(arg, elem_ty, align=align)
        view = fx.Tensor(fx.make_view(ptr, fx.make_layout((1, 1), (1, 1))))
        return fx.rocdl.make_buffer_tensor(view, max_size=True)

    stids = _flat_buffer(arg_stids, T.i32, 4)
    sweights = _flat_buffer(arg_sweights, T.f32, 4)
    out_bf16 = _flat_buffer(arg_out, T.bf16, 4)

    load_i32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
    load_f32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
    # gfx950+ has buffer_atomic_pk_add_bf16. gfx942 only has the global packed
    # form; emitting the buffer op there is LLVM "Cannot select BUFFER_ATOMIC_FADD
    # v2bf16" (same fork as moe_gemm_2stage / mxfp4_gemm2).
    if const_expr(not is_gfx942):
        atomic_bf16x2 = fx.make_copy_atom(
            fx.rocdl.BufferAtomicPkAdd(fx.BFloat16), fx.BFloat16
        )
    else:
        out_elems = global_typed_ptr(arg_out, T.bf16, align=4)

    def load_scalar(atom, src, index, elem_ty):
        frag = fx.make_rmem_tensor(1, elem_ty)
        fx.copy(atom, src[None, index], frag)
        return frag.load()[0]

    packed = []
    weight = []
    for mr in range_constexpr(M_REPS):
        sorted_pos = m_row + fx.Int32(mr * 8) + m_lane
        if const_expr(dense):
            packed.append(sorted_pos)
            weight.append(fx.Float32(1.0))
        else:
            packed.append(load_scalar(load_i32, stids, sorted_pos, fx.Int32))
            weight.append(load_scalar(load_f32, sweights, sorted_pos, fx.Float32))

    for i in range_constexpr(_kMChunks):
        row_base = fx.Int32(i * 16) + lane_div_16 * fx.Int32(4)
        for J in range_constexpr(num_acc_n):
            col = wave * fx.Int32(_n_per_wave) + fx.Int32(J * 16) + lane_mod_16
            vec = Vec(accm[i][J])
            for v in range_constexpr(4):
                idx = (row_base + fx.Int32(v)) * fx.Int32(BN) + col
                lds_base_fptr[idx] = fx.Float32(vec[v])

    gpu.barrier()

    for mr in range_constexpr(M_REPS):
        row_in_block = fx.Int32(mr * 8) + m_lane
        token_id = packed[mr] & fx.Int32(0x00FFFFFF)
        if token_id < i32_M:
            row_base_addr = (
                token_id * fx.Int32(N_OUT) + n_block_idx * fx.Int32(BN) + col_start
            )
            for s in range_constexpr(_s_count):
                idx0 = row_in_block * fx.Int32(BN) + col_start + fx.Int32(s * 64)
                v2 = Vec(
                    lds_vec_load(
                        lds_acc_base_i32,
                        idx0 * 4,
                        Vec.make_type(2, fx.Float32),
                        fx.Float32,
                        align=8,
                    )
                )
                pk = Vec.from_elements(
                    [v2[0] * weight[mr], v2[1] * weight[mr]], fx.Float32
                ).to(fx.BFloat16)
                out_off = row_base_addr + fx.Int32(s * 64)
                if const_expr(is_gfx942):
                    fx.atomic_add(
                        fx.recast_iter(out_elems.type, out_elems + out_off),
                        pk,
                        syncscope=fx.rocdl.SyncScope.Agent,
                    )
                else:
                    out_frag = fx.make_rmem_tensor(2, fx.BFloat16)
                    out_frag.store(pk)
                    fx.copy(atomic_bf16x2, out_frag, out_bf16[None, out_off])


@flyc.jit
def _reduce_bf16_epilog(
    lds_acc_base_i32,
    accm,
    arg_out,
    arg_stids,
    arg_sweights,
    m_row,
    n_block_idx,
    wave,
    lane,
    i32_M,
    BM,
    N_OUT,
    BN,
    TOPK,
    half_atomic=False,
):
    """Unique-row store into [token*topk+slot, N] for a follow-up moe_reduce.

    Same 4-wave N-split / MFMA acc layout and BufferCopy loads/stores as
    ``_atomic_bf16_epilog``. Writes routing-weighted bf16 into LDS, remaps to
    (MLane=8, NLane=32), and buffer-stores — no atomics. Invalid/padded rows
    are skipped; every valid (token, slot) is unique so a later topk sum is
    race-free.
    """
    _kMChunks = BM // 16
    M_REPS = BM // 8
    _n_per_wave = BN // 4
    num_acc_n = _n_per_wave // 16
    _s_count = BN // 64
    lane_div_16 = lane // fx.Int32(16)
    lane_mod_16 = lane % fx.Int32(16)
    lds_bf16 = lds_typed_ptr(lds_acc_base_i32, T.bf16)

    tx_i32 = fx.Int32(gpu.thread_id("x"))
    m_lane = tx_i32 // 32
    n_lane = tx_i32 % 32
    col_start = n_lane * 2

    def _flat_buffer(arg, elem_ty, align):
        ptr = global_typed_ptr(arg, elem_ty, align=align)
        view = fx.Tensor(fx.make_view(ptr, fx.make_layout((1, 1), (1, 1))))
        return fx.rocdl.make_buffer_tensor(view, max_size=True)

    stids = _flat_buffer(arg_stids, T.i32, 4)
    sweights = _flat_buffer(arg_sweights, T.f32, 4)
    out_bf16 = _flat_buffer(arg_out, T.bf16, 4)

    load_i32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
    load_f32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
    store_bf16x2 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.BFloat16)

    def load_scalar(atom, src, index, elem_ty):
        frag = fx.make_rmem_tensor(1, elem_ty)
        fx.copy(atom, src[None, index], frag)
        return frag.load()[0]

    if const_expr(half_atomic):
        out_elems = global_typed_ptr(arg_out, T.bf16, align=4)
    packed = []
    for mr in range_constexpr(M_REPS):
        sorted_pos = m_row + fx.Int32(mr * 8) + m_lane
        packed.append(load_scalar(load_i32, stids, sorted_pos, fx.Int32))

    for i in range_constexpr(_kMChunks):
        row_base = fx.Int32(i * 16) + lane_div_16 * fx.Int32(4)
        w0 = load_scalar(load_f32, sweights, m_row + row_base, fx.Float32)
        w1 = load_scalar(load_f32, sweights, m_row + row_base + fx.Int32(1), fx.Float32)
        w2 = load_scalar(load_f32, sweights, m_row + row_base + fx.Int32(2), fx.Float32)
        w3 = load_scalar(load_f32, sweights, m_row + row_base + fx.Int32(3), fx.Float32)
        for J in range_constexpr(num_acc_n):
            col = wave * fx.Int32(_n_per_wave) + fx.Int32(J * 16) + lane_mod_16
            vec = Vec(accm[i][J])
            bf4 = Vec.from_elements(
                [vec[0] * w0, vec[1] * w1, vec[2] * w2, vec[3] * w3],
                fx.Float32,
            ).to(fx.BFloat16)
            for v in range_constexpr(4):
                idx = (row_base + fx.Int32(v)) * fx.Int32(BN) + col
                lds_bf16[idx] = bf4[v]

    gpu.barrier()

    for mr in range_constexpr(M_REPS):
        row_in_block = fx.Int32(mr * 8) + m_lane
        token_id = packed[mr] & fx.Int32(0x00FFFFFF)
        if const_expr(half_atomic):
            slot = fx.Int32(0)
            out_row = token_id
        else:
            # Use a logical shift for slots 128..255.
            slot = packed[mr].shrui(fx.Int32(24))
            out_row = token_id * fx.Int32(TOPK) + slot
        if (token_id < i32_M) & (slot < fx.Int32(TOPK)):
            row_base_addr = (
                out_row * fx.Int32(N_OUT) + n_block_idx * fx.Int32(BN) + col_start
            )
            for s in range_constexpr(_s_count):
                idx0 = row_in_block * fx.Int32(BN) + col_start + fx.Int32(s * 64)
                pk = Vec(
                    lds_vec_load(
                        lds_acc_base_i32,
                        idx0 * 2,
                        Vec.make_type(2, fx.BFloat16),
                        fx.BFloat16,
                        align=4,
                    )
                )
                out_frag = fx.make_rmem_tensor(2, fx.BFloat16)
                out_frag.store(pk)
                out_off = row_base_addr + fx.Int32(s * 64)
                if const_expr(half_atomic):
                    fx.atomic_add(
                        fx.recast_iter(out_elems.type, out_elems + out_off),
                        pk,
                        syncscope=fx.rocdl.SyncScope.Agent,
                    )
                else:
                    fx.copy(store_bf16x2, out_frag, out_bf16[None, out_off])


def _gemm2_body_a16w4(
    lds_raw_ptr,
    arg_a,
    arg_bq,
    arg_bscale,
    arg_eids,
    arg_stids,
    arg_sweights,
    arg_out,
    bx_i32,
    lane,
    wave,
    i32_M,
    *,
    BM,
    TILE_N,
    TILE_K,
    N_OUT,
    INTER,
    NE,
    b_cache_mod=2,
    w_dtype="fp4",
    rocm_arch="",
    use_reduce=False,
    half_atomic=False,
    topk=1,
    dense=False,
    a_rows=None,
    arg_bias=None,
    a_dtype="bf16",
    fp8_subnormals=False,
    row_mode="sorted",
    arg_a_scale=None,
    arg_sref=None,
    stride_m=0,
):
    """a16w4/a16wi4/a16w16 stage2 body. K=inter_dim (contraction), N=model_dim (N_OUT).

    A = bf16 stage1 intermediate by SORTED position. W2 = mxfp4/int4/bf16 (see gemm1).
    Output = routing-weighted bf16: atomic-fadd scatter to [tokens, model_dim], or
    with the reduce epilogue one row per route, [tokens * topk, model_dim].

    ``dense=True`` is the shared-expert prologue. A is the shared bf16
    ``[a_rows, inter_dim]`` intermediate by token (a row past ``a_rows`` reads 0).
    ``arg_bq`` is the W2 of that expert. Each row adds into its token at weight 1.0.

    ``arg_bias`` (optional) is the per-expert f32 bias ``[NE, N_OUT]``. It is added to
    the GEMM result before the routing weight is applied.

    ``a_dtype="fp8"`` (gfx942, mxfp4 W): A is the intermediate quantized per sorted row
    (one row is one route and K is inter_dim, so a per-row scale is constant over K)
    with f32 scales ``arg_a_scale[sorted_size]``; each accumulator is multiplied by its
    row's scale and its column's 2^s_ref (``arg_sref``) before the epilogue.
    """
    _is_gfx942 = str(rocm_arch).startswith("gfx942")
    _is_a_fp8 = a_dtype == "fp8"
    elem_bytes = 1 if _is_a_fp8 else 2
    KH_TILE_BYTES = TILE_K * elem_bytes
    LDS_STRIDE = TILE_K
    K = INTER
    K_TILES_TOTAL = K // TILE_K
    m_repeat = BM // 16
    k_unroll = TILE_K // 32
    # 4 waves split the TILE_N tile (matches the atomic-epilog wave-split).
    _n_per_wave = TILE_N // 4
    num_acc_n = _n_per_wave // 16
    k_blocks16 = KH_TILE_BYTES // 16
    _num_n_blocks = N_OUT // TILE_N

    lane_div_16 = lane // fx.Int32(16)
    lane_mod_16 = lane % fx.Int32(16)

    m_block_idx = bx_i32 // fx.Int32(_num_n_blocks)
    n_block_idx = bx_i32 % fx.Int32(_num_n_blocks)
    if const_expr(dense):
        assert (
            not use_reduce
        ), "the dense shared-expert prologue needs the atomic epilog"
        e = fx.Int32(0)
    else:
        e = rocdl.readfirstlane(T.i32, _raw(_global_i32_at(arg_eids, m_block_idx)))
        if const_expr(row_mode != "sorted"):
            first_row = (fx.Int32(e) // fx.Int32(1024)) & fx.Int32(16383)
            end_row = first_row + (fx.Int32(e) // fx.Int32(16777216)) + fx.Int32(1)
            e = fx.Int32(e) & fx.Int32(1023)
    m_row = m_block_idx * fx.Int32(stride_m or BM)
    by_n = n_block_idx * fx.Int32(TILE_N)

    # ---- B (weight) operand path: layouts + buffer resources + load closures ----
    # Shared verbatim with gemm1 (see utils.make_b_loader); stage2's N is model_dim and
    # its K is inter_dim (the contraction).
    b_loader = make_b_loader(
        arg_bq,
        arg_bscale,
        N_OUT=N_OUT,
        K=K,
        NE=NE,
        e=e,
        lane_div_16=lane_div_16,
        lane_mod_16=lane_mod_16,
        TILE_K=TILE_K,
        w_dtype=w_dtype,
        b_cache_mod=b_cache_mod,
        rocm_arch=rocm_arch,
        a_dtype=a_dtype,
        arg_sref=arg_sref,
        fp8_subnormals=fp8_subnormals,
    )

    # ---- A path (shared with gemm1, see utils.make_a_loader) -------------------
    # A row = SORTED position m_row + row_local; the whole block (256 threads) stages one
    # BM x TILE_K tile. FP8 uses two slots, BF16 uses one. Both XOR-swizzle LDS.
    c_k_div4 = (K * elem_bytes) // 4
    slots = 2 if _is_a_fp8 else 1
    inline = row_mode in ("compact1", "compact4")
    source_row = first_row if const_expr(row_mode != "sorted") else m_row
    # Use a 64-bit tile base so large sorted intermediates cannot wrap a
    # 32-bit buffer offset. A compact tile ends at its expert's last route.
    if const_expr(dense):
        _a_num_bytes = fx.Int64(rows_in_tile(a_rows, m_row, BM)) * fx.Int64(
            c_k_div4 * 4
        )
    elif const_expr(row_mode == "compact"):
        _a_num_bytes = fx.Int64(end_row - first_row) * fx.Int64(K)
    else:
        _a_num_bytes = fx.Int64(BM * c_k_div4 * 4)
    a_loader = make_a_loader(
        lds_raw_ptr,
        num_i32=BM * LDS_STRIDE * elem_bytes * slots // 4,
        k_grp_base_bytes=fx.Int32(0) if const_expr(slots == 2) else None,
        A_SLOT_BYTES=BM * KH_TILE_BYTES,
        BM=BM,
        TILE_K=TILE_K,
        KH_TILE_BYTES=KH_TILE_BYTES,
        k_blocks16=k_blocks16,
        lane_div_16=lane_div_16,
        lane_mod_16=lane_mod_16,
        swizzle=True,
        paired_read=_is_a_fp8,
        a_ptr=arg_a + fx.Int64(source_row) * fx.Int64(c_k_div4 * 4),
        a_num_bytes=_a_num_bytes,
        a_load_threads=256,
        row_base_dwords=lambda row_local: row_local * fx.Int32(c_k_div4),
        dma_cache_mod=b_cache_mod,
        dma_via_vgpr=_is_gfx942,
        a_dtype=a_dtype,
    )

    # ---- N-column addressing (W2 cols of model_dim; wave owns _n_per_wave) ------
    n_tile_base = wave * fx.Int32(_n_per_wave)
    cols = [
        b_loader.col(by_n, n_tile_base, fx.Int32(ni * 16))
        for ni in range_constexpr(num_acc_n)
    ]

    # ---- accumulators: accm[mi][ni] f32[4] (layout the atomic epilog expects) --
    acc_layout = fx.make_layout(4, 1)
    accm = [
        [fx.make_rmem_tensor(acc_layout, fx.Float32) for _ in range(num_acc_n)]
        for _ in range(m_repeat)
    ]
    zero4 = fx.full(4, 0.0, fx.Float32)
    for mi in range_constexpr(m_repeat):
        for ni in range_constexpr(num_acc_n):
            accm[mi][ni].store(zero4)

    # Arch-gate: gfx950 K=32 (one MFMA/K-step); gfx942 splits each v8bf16 into
    # two v4bf16 halves -> TWO 16x16x16 MFMAs into the same acc (no 16x16x32 on gfx942).
    # gfx942 fp8 does have 16x16x32, so that mode is one MFMA per K-step again.
    if const_expr(_is_a_fp8):
        mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fx.Float8E4M3FNUZ))
    elif const_expr(_is_gfx942):
        mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 16, fx.BFloat16))
    else:
        mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fx.BFloat16))

    if const_expr(_is_a_fp8):
        _mma = functools.partial(_mma_fp8, mma_atom)
    else:
        _mma = functools.partial(_mma_bf16, mma_atom, _is_gfx942)

    if const_expr(not _is_a_fp8 and _is_gfx942 and K_TILES_TOTAL > 1):
        # Load the next A tile while this one runs its MFMAs, K outermost.
        a_loader.store_tile(fx.Int32(0))
        for kt in range_constexpr(K_TILES_TOTAL):
            base_k = fx.Int32(kt * TILE_K)
            b_raw = [b_loader.load_raw(base_k, c) for c in cols]
            b_sc = [b_loader.load_scale(base_k, c) for c in cols]
            rocdl.s_waitcnt(lgkmcnt=0)
            gpu.barrier()
            if const_expr(kt + 1 < K_TILES_TOTAL):
                a_nxt = a_loader.issue_tile(fx.Int32((kt + 1) * TILE_K))
            for ku in range_constexpr(k_unroll):
                a_ku = [a_loader.load(mi, ku) for mi in range_constexpr(m_repeat)]
                for ni in range_constexpr(num_acc_n):
                    bb = b_loader.upconvert(b_raw[ni], ku, b_sc[ni][ku])
                    for mi in range_constexpr(m_repeat):
                        _mma(accm[mi][ni], a_ku[mi], bb)
            if const_expr(kt + 1 < K_TILES_TOTAL):
                gpu.barrier()
                a_loader.commit_tile(a_nxt)
    elif const_expr(not _is_a_fp8):
        for kt in range_constexpr(K_TILES_TOTAL):
            base_k = fx.Int32(kt * TILE_K)
            a_loader.store_tile(base_k)
            b_raw = [b_loader.load_raw(base_k, c) for c in cols]
            b_sc = [b_loader.load_scale(base_k, c) for c in cols]
            gpu.barrier()
            for ni in range_constexpr(num_acc_n):
                for ku in range_constexpr(k_unroll):
                    bb = b_loader.upconvert(b_raw[ni], ku, b_sc[ni][ku])
                    for mi in range_constexpr(m_repeat):
                        a8 = a_loader.load(mi, ku)
                        _mma(accm[mi][ni], a8, bb)
            gpu.barrier()

    else:
        # Two slots for A, with up to two compressed B tiles in flight.
        ahead = min(2, K_TILES_TOTAL)

        def issue_b(tile):
            k = fx.Int32(tile * TILE_K)
            sc = [b_loader.load_scale_raw(k, c) for c in cols]
            raw = [b_loader.load_raw(k, c) for c in cols]
            return k, raw, sc

        if const_expr(not inline):
            a_loader.store_tile(fx.Int32(0))
        pending = {}
        for i in range_constexpr(ahead):
            pending[i] = issue_b(i)
        if const_expr(inline):
            shared = fx.Int32(fx.ptrtoint(lds_raw_ptr))
            if const_expr(row_mode == "compact4"):
                _few_rows(
                    arg_a, shared, source_row, wave, lane, arg_stids, m_row, i32_M, K
                )
                few_scales = lds_typed_ptr(shared, T.f32)
                scales = [
                    fx.Float32(few_scales[fx.Int32(K + v)]) for v in range_constexpr(4)
                ]
            else:
                solo_scale = _single_row(arg_a, shared, source_row, wave, lane, K)
                scales = [solo_scale] * 4
            words = lds_typed_ptr(shared, T.i32)
        for kt in range_constexpr(K_TILES_TOTAL):
            if const_expr(not inline):
                gpu.barrier()
                if const_expr(kt + 1 < K_TILES_TOTAL):
                    next_a = a_loader.issue_tile(fx.Int32((kt + 1) * TILE_K))
            if const_expr(kt + ahead < K_TILES_TOTAL):
                pending[kt + ahead] = issue_b(kt + ahead)
            k, raw, sc = pending.pop(kt)
            if const_expr(inline):
                a = [[]]
                for ku in range_constexpr(k_unroll):
                    idx = lane_div_16 * fx.Int32(8) + fx.Int32(
                        kt * TILE_K // 4 + (ku // 4) * 32 + (ku % 4) * 2
                    )
                    if const_expr(row_mode == "compact4"):
                        idx = idx + (lane_mod_16 % fx.Int32(4)) * fx.Int32(K // 4)
                    u, v = _fp8_kperm_dwords(words[idx], words[idx + 1])
                    a[0].append(
                        fx.Vector.from_elements([_raw(u), _raw(v)], fx.Int32).bitcast(
                            fx.Float8E4M3FNUZ
                        )
                    )
            else:
                a = [
                    [
                        a_loader.load(mi, ku, kt % slots)
                        for ku in range_constexpr(k_unroll)
                    ]
                    for mi in range_constexpr(m_repeat)
                ]
            for ni in range_constexpr(num_acc_n):
                tab = b_loader.convert_scale(k, cols[ni], sc[ni])
                for ku in range_constexpr(k_unroll):
                    bb = b_loader.upconvert(raw[ni], ku, tab[ku])
                    for mi in range_constexpr(m_repeat):
                        _mma(accm[mi][ni], a[mi][ku], bb)
            if const_expr(not inline and kt + 1 < K_TILES_TOTAL):
                a_loader.commit_tile(next_a, (kt + 1) % slots)

    if const_expr(_is_a_fp8):
        # Undo the two factors the fp8 MFMA could not carry. Element v of accm[mi][ni]
        # is sorted row m_row + mi*16 + lane_div_16*4 + v and column cols[ni]. Rows
        # past the live ones read in-bounds scales (sized to the sorted buffer) and are
        # dropped by the epilogue's token_id < i32_M test like in the bf16 path.
        a_scale_ptr = global_typed_ptr(arg_a_scale, T.f32)
        sref = [_e8m0_byte_to_f32(c.sref, fx.Int32(0)) for c in cols]
        for mi in range_constexpr(m_repeat):
            row_base = source_row + fx.Int32(mi * 16) + lane_div_16 * fx.Int32(4)
            a_sc = [
                (
                    scales[v]
                    if const_expr(inline)
                    else fx.Float32(a_scale_ptr[row_base + fx.Int32(v)])
                )
                for v in range_constexpr(4)
            ]
            for ni in range_constexpr(num_acc_n):
                va = Vec(fx.memref_load_vec(accm[mi][ni]))
                accm[mi][ni].store(
                    Vec.from_elements(
                        [va[v] * (a_sc[v] * sref[ni]) for v in range_constexpr(4)],
                        fx.Float32,
                    )
                )

    if const_expr(arg_bias is not None):
        # One bias per lane and 16-column group: every row of the tile belongs to
        # expert e, and both epilogs apply the routing weight after this.
        _bias_col = e * fx.Int32(N_OUT) + by_n + n_tile_base + lane_mod_16
        for ni in range_constexpr(num_acc_n):
            _b = fx.Float32(_global_f32_at(arg_bias, _bias_col + fx.Int32(ni * 16)))
            _b4 = Vec.from_elements([_b] * 4, fx.Float32)
            for mi in range_constexpr(m_repeat):
                accm[mi][ni].store(Vec(accm[mi][ni].load()) + _b4)

    gpu.barrier()
    lds_acc_base_i32 = fx.Int32(fx.ptrtoint(lds_raw_ptr))
    accm_v = [
        [accm[i][J].load().ir_value() for J in range(num_acc_n)]
        for i in range(m_repeat)
    ]
    if const_expr(use_reduce or half_atomic):
        _reduce_bf16_epilog(
            lds_acc_base_i32,
            accm_v,
            arg_out,
            arg_stids,
            arg_sweights,
            m_row,
            n_block_idx,
            wave,
            lane,
            i32_M,
            BM,
            N_OUT,
            TILE_N,
            topk,
            half_atomic,
        )
    else:
        _atomic_bf16_epilog(
            lds_acc_base_i32,
            accm_v,
            arg_out,
            arg_stids,
            arg_sweights,
            m_row,
            n_block_idx,
            wave,
            lane,
            i32_M,
            BM,
            N_OUT,
            TILE_N,
            _is_gfx942,
            dense,
        )


def gemm2_a16w4_grid(
    BM, *, N_OUT, TILE_N, max_m_blocks, persist=False, shared_tiles=0, num_cu=None
):
    """Flattened launch grid for a16w4 gemm2.

    Non-persistent (default): one CTA per (m-block x n-block) tile over padded
    ``max_m_blocks``. Persistent: cap to ``min(total_work, num_cu)`` CTAs (only when
    padded work > ``num_cu*4``); each CTA loops over its real work-tiles.
    ``shared_tiles`` adds the shared-expert tiles (``a16w4_shared_tiles``).

    The CU cap is set at launch and does not affect the kernel cache key.
    """
    total_work = int(max_m_blocks) * (N_OUT // TILE_N) + int(shared_tiles)
    if persist and num_cu is None:
        try:
            num_cu = get_cu_num()
        except Exception:  # noqa: BLE001
            num_cu = DEFAULT_NUM_CU
    if persist and total_work > num_cu * 4:
        return min(total_work, num_cu)
    return total_work


@aot_factory("moe_a16wmix_gemm2")
@functools.cache
def compile_gemm2_a16w4_port(
    BM=32,
    *,
    NE,
    N_OUT,
    D_INTER,
    TILE_N=256,
    TILE_K=256,
    xcd_swizzle=1,
    num_xcds: int = 8,
    b_cache_mod=2,
    waves_per_eu=None,
    w_dtype="fp4",
    persist=False,
    rocm_arch,
    epilog="atomic",
    topk=1,
    reuse_lds=None,
    use_valid_token_count=False,
    shared_tile_n=None,
    shared_tile_m=None,
    shared_tile_k=None,
    shared_w_dtype="bf16",
    enable_bias=False,
    # Each JIT launcher caches compiled HIP handles on its own device.
    device=None,
    a_dtype="bf16",
    fp8_subnormals=False,
    row_mode="sorted",
    stream_tail=False,
):
    """a16w4/a16wi4/a16w16 (bf16 intermediate A x mxfp4/int4/bf16 W2) stage2 builder.

    N_OUT = model_dim (down-proj output). D_INTER = inter_dim (contraction).
    ``epilog="atomic"``: routing-weighted scatter into [tokens, model_dim].
    ``epilog="reduce"``: unique [token*topk+slot, N] rows (caller runs moe_reduce).
    ``use_valid_token_count`` (atomic only): bound scatter rows by
    min(cumsum[1], M) -- a LocalToken sort pads with token id = real count, which
    is still < M when M is a padded (cudagraph) row count.

    The epilog stages its f32 scratch at LDS offset 0, over the A tile, after the
    K-loop barrier. ``reuse_lds`` sizes the atomic-epilog LDS to that overlap,
    max(A tile, f32 scratch), instead of their sum; the code and the result are the
    same, only the occupancy changes. ``None`` (the default) does so on gfx942 for
    fp4 W2 with the atomic epilog and no shared expert, when it fits the LDS;
    ``True`` requires it (gfx942 fp4 atomic only); ``False`` keeps the sum.

    The launch index always round-robins across ``num_xcds`` XCDs.
    ``xcd_swizzle`` (>0) also groups M blocks for L2 locality.

    ``shared_tile_n`` adds the optional shared-expert prologue (atomic epilog only).
    ``None`` (the default) keeps the kernel, its name and its launch signature. With a
    value, the launch takes three more pointers: ``arg_sh_a`` is the bf16 ``[M, D_INTER]``
    shared intermediate from gemm1, ``arg_sh_w`` the shared W2 ``[N_OUT, D_INTER]`` in
    the ``shuffle_weight`` (16, 16) layout and ``arg_sh_ws`` its scales:
    ``shared_w_dtype="bf16"`` (raw bf16 W2, ``arg_sh_ws`` not read) or ``"fp8"`` (MXFP8:
    fp8 e4m3 codes + ``shuffle_scale`` e8m0 scales, scaled to bf16 in registers; the
    output is bitwise that of the bf16 W2 upcast), as in gemm1. The first
    ``a16w4_shared_tiles`` program ids (work indices when persistent) add the shared
    output into every token at weight 1.0. The routed tiles follow in their usual
    order. The shared tile is ``shared_tile_m x shared_tile_n x shared_tile_k``; an
    unset value uses the routed BM or TILE_K. The LDS size is the larger of the two.

    ``enable_bias=True`` adds per-expert bias for FP4 weights. The default keeps
    the kernel, its name and its launch signature. The bias variant takes one more
    pointer after ``arg_out``: ``arg_bias`` is f32 ``[NE, N_OUT]``, added to the GEMM
    result before the routing weight. It is not available with the shared-expert
    prologue.

    ``a_dtype="fp8"`` (gfx942, mxfp4 W, non-persistent) builds the fp8 MFMA variant: A
    is the intermediate quantized per sorted row to e4m3fnuz, and the kernel takes two
    extra pointers, the f32 per-row A scale and the ``[E, N_OUT]`` u8 per-column
    reference exponent. The default ``"bf16"`` kernel is unchanged. The shared-expert
    prologue is bf16-A only.
    """
    assert w_dtype in (
        "fp4",
        "int4",
        "bf16",
    ), f"w_dtype must be 'mxfp4', 'int4' or 'bf16', got {w_dtype!r}"
    if w_dtype in ("fp4", "int4") and (TILE_K <= 0 or TILE_K % 128):
        raise ValueError(
            f"{w_dtype} TILE_K must be a positive multiple of 128, got {TILE_K}"
        )
    assert a_dtype in (
        "bf16",
        "fp8",
    ), f"a_dtype must be 'bf16' or 'fp8', got {a_dtype!r}"
    assert a_dtype == "bf16" or (
        w_dtype == "fp4" and not persist and str(rocm_arch).startswith("gfx942")
    ), (
        f"a_dtype='fp8' needs mxfp4 W, non-persist, gfx942: "
        f"{w_dtype=} {persist=} {rocm_arch=}"
    )
    _half_atomic = a_dtype == "fp8" and epilog == "atomic"
    if epilog not in ("atomic", "reduce"):
        raise ValueError(f"epilog must be 'atomic' or 'reduce', got {epilog!r}")
    _reuse_qualified = (
        str(rocm_arch).split(":", 1)[0] == "gfx942"
        and w_dtype == "fp4"
        and epilog == "atomic"
    )
    if reuse_lds and not _reuse_qualified:
        raise NotImplementedError(
            "LDS reuse is validated only for gfx942 fp4 atomic stage2"
        )
    if enable_bias and a_dtype != "bf16":
        raise ValueError("per-expert bias requires BF16 activations")
    if enable_bias and w_dtype != "fp4":
        raise ValueError("per-expert bias requires FP4 weights")
    if enable_bias and shared_tile_n is not None:
        raise NotImplementedError("the shared-expert prologue takes no bias")
    _use_reduce = epilog == "reduce"
    use_valid_token_count = bool(use_valid_token_count and not _use_reduce)
    _topk = int(topk) if _use_reduce else 1
    if _use_reduce and _topk < 1:
        raise ValueError(f"reduce epilog requires topk>=1, got {_topk}")
    _K = D_INTER
    assert _K % TILE_K == 0, f"D_INTER (K) must be a multiple of {TILE_K}, got {_K}"
    assert (
        N_OUT % TILE_N == 0
    ), f"model_dim (N_OUT) must be a multiple of {TILE_N}, got {N_OUT}"
    # 4 waves split TILE_N (TILE_N//4 cols each) -> num_acc_n = (TILE_N//4)//16.
    # num_acc_n==0 makes every accumulate/store loop empty -> silent all-zero
    # output that times fast (e.g. TILE_N=32). Require TILE_N >= 64.
    assert (
        TILE_N // 4
    ) >= 16, f"TILE_N//4 must be >= 16 (num_acc_n>=1), got TILE_N={TILE_N}"
    # Whole 16-wide groups per N-wave, else num_acc_n truncates and drops columns.
    assert TILE_N % 64 == 0, (
        f"TILE_N must be a multiple of 64 (else num_acc_n truncates and drops "
        f"columns), got TILE_N={TILE_N}"
    )
    assert BM % 16 == 0, f"BM must be a multiple of 16, got {BM}"
    _num_n_blocks = N_OUT // TILE_N
    KH_TILE_BYTES = TILE_K * (1 if a_dtype == "fp8" else 2)

    _a_bytes = BM * KH_TILE_BYTES * (2 if a_dtype == "fp8" else 1)
    _reuse_bytes = max(_a_bytes, BM * TILE_N * (2 if _half_atomic else 4))
    if reuse_lds or (reuse_lds is None and _reuse_qualified and shared_tile_n is None):
        from aiter.jit.utils.chip_info import get_lds_capacity_bytes

        lds_capacity = get_lds_capacity_bytes(str(rocm_arch))
        if reuse_lds is None:
            reuse_lds = _reuse_bytes <= lds_capacity
        elif _reuse_bytes > lds_capacity:
            raise NotImplementedError(
                f"a16w4 gemm2 requires {_reuse_bytes} LDS bytes, "
                f"exceeding {rocm_arch} capacity {lds_capacity}"
            )
    reuse_lds = bool(reuse_lds)
    if _use_reduce:
        _lds_bytes = max(_a_bytes, BM * TILE_N * 2)
    elif reuse_lds:
        _lds_bytes = _reuse_bytes
    else:
        _lds_bytes = _a_bytes + BM * TILE_N * 4
    if row_mode in ("compact1", "compact4"):
        # Reuse the quantized rows after all waves finish reading them.
        rows = 1 if row_mode == "compact1" else 4
        _lds_bytes = max(
            rows * D_INTER + 16, BM * TILE_N * (2 if _use_reduce or _half_atomic else 4)
        )

    if shared_tile_n is not None:
        assert (
            a_dtype == "bf16"
        ), "the shared-expert prologue has no fp8-A path (arg_a_scale/arg_sref)"
        assert not _use_reduce, "the shared-expert prologue needs epilog='atomic'"
        if reuse_lds:
            raise NotImplementedError("the shared-expert prologue has no reuse_lds")
        assert (
            shared_tile_n % 64 == 0 and N_OUT % shared_tile_n == 0
        ), f"shared_tile_n must divide N_OUT and be a multiple of 64, got {shared_tile_n}"
        SH_BM = shared_tile_m or BM
        SH_TK = shared_tile_k or TILE_K
        assert shared_w_dtype in (
            "bf16",
            "fp8",
        ), f"shared_w_dtype must be 'bf16' or 'fp8', got {shared_w_dtype!r}"
        assert (
            shared_w_dtype == "bf16" or SH_TK % 128 == 0
        ), f"an fp8 shared_tile_k must be a multiple of 128, got {SH_TK}"
        # The A-LDS XOR swizzle masks the row with (TILE_K*2/16 - 1).
        assert (
            SH_TK & (SH_TK - 1) == 0
        ), f"shared_tile_k must be a power of two, got {SH_TK}"
        assert SH_BM % 16 == 0, f"shared_tile_m must be a multiple of 16, got {SH_BM}"
        assert (
            D_INTER % SH_TK == 0
        ), f"D_INTER must be a multiple of shared_tile_k, got {D_INTER}"
    _wd_tag = "" if w_dtype == "fp4" else f"_{w_dtype}"
    _ad_tag = "" if a_dtype == "bf16" else f"_a{a_dtype}"
    if row_mode != "sorted":
        _ad_tag += "_" + row_mode
    if fp8_subnormals:
        _ad_tag += "_sub"
    _name = (
        f"gemm2_a16w4{_wd_tag}{_ad_tag}_port_ne{NE}_h{N_OUT}_i{_K}_bm{BM}_tn{TILE_N}"
    )
    if _half_atomic:
        _name += "_half"
    if reuse_lds and not _use_reduce:
        _name += "_ldsreuse"
    if stream_tail:
        assert a_dtype == "fp8" and BM == 64 and row_mode == "compact"
        _name += "_stream_tail"
    if b_cache_mod != 2:
        _name += f"_bcm{b_cache_mod}"
    if xcd_swizzle > 0:
        _name += f"_xcd{xcd_swizzle}"
    # Round-robin uses num_xcds even when xcd_swizzle is zero.
    if num_xcds != 8:
        _name += f"_nxcd{num_xcds}"
    if waves_per_eu:
        _name += f"_w{waves_per_eu}"
    if persist:
        _name += "_persist"
    if _use_reduce:
        _name += f"_reduce_tk{_topk}"
    if use_valid_token_count:
        _name += "_valid_tokens"

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, _lds_bytes, 16]

    if a_dtype == "fp8":
        # Same kernel as below plus the A-scale and s_ref pointers; a separate
        # definition so the bf16 kernel's argument list stays as it is.
        @flyc.kernel(name=_name, known_block_size=[256, 1, 1])
        def gemm2_fp8_kernel(
            arg_a: fx.Int64,
            arg_bq: fx.Int64,
            arg_bscale: fx.Int64,
            arg_eids: fx.Int64,
            arg_cumsum: fx.Int64,
            arg_stids: fx.Int64,
            arg_sweights: fx.Int64,
            i32_M: fx.Int32,
            i32_max_m_blocks: fx.Int32,
            arg_a_scale: fx.Int64,
            arg_sref: fx.Int64,
            arg_out: fx.Int64,
        ):
            lds_raw_ptr = fx.SharedAllocator().allocate(SharedStorage).peek().raw.ptr
            tx_i32 = fx.Int32(gpu.thread_id("x"))
            bx_i32 = fx.Int32(gpu.block_id("x"))
            lane = tx_i32 % 64
            # ROCDL marks the wave ID uniform for SGPR addressing.
            wave = rocdl.readfirstlane(T.i32, tx_i32 // 64)
            cumsum0 = _global_i32_at(arg_cumsum, fx.Int32(0))
            total_m_blocks = cumsum0 // fx.Int32(BM)
            bound = total_m_blocks * fx.Int32(_num_n_blocks)
            row_limit = i32_M
            if const_expr(use_valid_token_count):
                valid_tokens = _global_i32_at(arg_cumsum, fx.Int32(1))
                row_limit = (valid_tokens < i32_M).select(valid_tokens, i32_M)
            _xcd_np = xcd_tile_map(
                bound, total_m_blocks, _num_n_blocks, xcd_swizzle, num_xcds
            )

            if bx_i32 < bound:
                tile = _xcd_np(bx_i32)

                def _subtile(rows):
                    _gemm2_body_a16w4(
                        lds_raw_ptr,
                        arg_a,
                        arg_bq,
                        arg_bscale,
                        arg_eids,
                        arg_stids,
                        arg_sweights,
                        arg_out,
                        tile,
                        lane,
                        wave,
                        row_limit,
                        BM=rows,
                        stride_m=BM,
                        TILE_N=TILE_N,
                        TILE_K=TILE_K,
                        N_OUT=N_OUT,
                        INTER=_K,
                        NE=NE,
                        b_cache_mod=2 if stream_tail and rows < BM else b_cache_mod,
                        w_dtype=w_dtype,
                        rocm_arch=rocm_arch,
                        use_reduce=_use_reduce,
                        half_atomic=_half_atomic,
                        topk=_topk,
                        a_dtype=a_dtype,
                        arg_a_scale=arg_a_scale,
                        arg_sref=arg_sref,
                        fp8_subnormals=fp8_subnormals,
                        row_mode=row_mode,
                    )

                _mxfp4_subtile(
                    tile,
                    _num_n_blocks,
                    BM,
                    row_mode,
                    arg_eids,
                    arg_stids,
                    row_limit,
                    _subtile,
                )

        @flyc.jit
        def launch_gemm2_fp8(
            arg_a: fx.Int64,
            arg_bq: fx.Int64,
            arg_bscale: fx.Int64,
            arg_eids: fx.Int64,
            arg_cumsum: fx.Int64,
            arg_stids: fx.Int64,
            arg_sweights: fx.Int64,
            i32_M: fx.Int32,
            i32_max_m_blocks: fx.Int32,
            i32_grid: fx.Int32,
            arg_a_scale: fx.Int64,
            arg_sref: fx.Int64,
            arg_out: fx.Int64,
            stream: fx.Stream,
        ):
            grid_x = fx.Int64(i32_grid)
            gemm2_fp8_kernel(
                arg_a,
                arg_bq,
                arg_bscale,
                arg_eids,
                arg_cumsum,
                arg_stids,
                arg_sweights,
                i32_M,
                i32_max_m_blocks,
                arg_a_scale,
                arg_sref,
                arg_out,
                value_attrs=(
                    {"rocdl.waves_per_eu": waves_per_eu} if waves_per_eu else None
                ),
            ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

        return launch_gemm2_fp8

    @flyc.kernel(name=_name, known_block_size=[256, 1, 1])
    def gemm2_kernel(
        arg_a: fx.Int64,
        arg_bq: fx.Int64,
        arg_bscale: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_stids: fx.Int64,
        arg_sweights: fx.Int64,
        i32_M: fx.Int32,
        i32_max_m_blocks: fx.Int32,
        arg_out: fx.Int64,
    ):
        if const_expr(reuse_lds):
            lds_raw_ptr = (
                fx.SharedAllocator()
                .allocate(fx.Array[fx.Uint8, _lds_bytes, 16])
                .peek()
                .ptr
            )
        else:
            lds_raw_ptr = fx.SharedAllocator().allocate(SharedStorage).peek().raw.ptr
        tx_i32 = fx.Int32(gpu.thread_id("x"))
        bx_i32 = fx.Int32(gpu.block_id("x"))
        lane = tx_i32 % 64
        wave = rocdl.readfirstlane(T.i32, tx_i32 // 64)
        cumsum0 = _global_i32_at(arg_cumsum, fx.Int32(0))
        total_m_blocks = cumsum0 // fx.Int32(BM)
        bound = total_m_blocks * fx.Int32(_num_n_blocks)
        row_limit = i32_M
        if const_expr(use_valid_token_count):
            valid_tokens = _global_i32_at(arg_cumsum, fx.Int32(1))
            row_limit = (valid_tokens < i32_M).select(valid_tokens, i32_M)

        # Bijective XCD round-robin over valid tiles [0, bound) to balance per-XCD/HBM
        # traffic; xcd_swizzle>0 also M-group-swizzles for per-XCD L2 locality.
        _NXCD = num_xcds
        _xq = _udiv(bound, _NXCD)
        _xr = _umod(bound, _NXCD)
        _SW = xcd_swizzle

        def _xcd_np(pid):
            xc = _umod(pid, _NXCD)
            wgid = xc * _xq + fx.min(xc, _xr) + _udiv(pid, _NXCD)
            if const_expr(_SW <= 0):
                return wgid
            _ng = fx.Int32(_SW * _num_n_blocks)
            group_id = wgid // _ng
            first_pid_m = group_id * fx.Int32(_SW)
            remaining_m = total_m_blocks - first_pid_m
            group_size_m = fx.min(remaining_m, fx.Int32(_SW))
            wig = wgid % _ng
            m_block = first_pid_m + (wig % group_size_m)
            n_block = wig // group_size_m
            return m_block * fx.Int32(_num_n_blocks) + n_block

        def _run_tile(tile):
            _gemm2_body_a16w4(
                lds_raw_ptr,
                arg_a,
                arg_bq,
                arg_bscale,
                arg_eids,
                arg_stids,
                arg_sweights,
                arg_out,
                tile,
                lane,
                wave,
                row_limit,
                BM=BM,
                TILE_N=TILE_N,
                TILE_K=TILE_K,
                N_OUT=N_OUT,
                INTER=_K,
                NE=NE,
                b_cache_mod=b_cache_mod,
                w_dtype=w_dtype,
                rocm_arch=rocm_arch,
                use_reduce=_use_reduce,
                topk=_topk,
            )

        if const_expr(persist):
            # Persistent CU-limited grid: each CTA does tile bx_i32 then
            # strides by grid size over [0, bound); _xcd_np maps every visited index, so
            # each tile runs once (same mapping as non-persistent). Loop-top barrier
            # separates the prev tile's epilog LDS from the next tile's A-DMA.
            grid_nb = fx.Int32(gpu.grid_dim.x)
            if bx_i32 < bound:
                _run_tile(_xcd_np(bx_i32))
            for iv in range(bx_i32 + grid_nb, bound, gpu.grid_dim.x):
                gpu.barrier()
                _run_tile(_xcd_np(fx.Int32(iv)))
        else:
            if bx_i32 < bound:
                _run_tile(_xcd_np(bx_i32))

    @flyc.jit
    def launch_gemm2(
        arg_a: fx.Int64,
        arg_bq: fx.Int64,
        arg_bscale: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_stids: fx.Int64,
        arg_sweights: fx.Int64,
        i32_M: fx.Int32,
        i32_max_m_blocks: fx.Int32,
        i32_grid: fx.Int32,
        arg_out: fx.Int64,
        stream: fx.Stream,
    ):
        grid_x = fx.Int64(i32_grid)
        gemm2_kernel(
            arg_a,
            arg_bq,
            arg_bscale,
            arg_eids,
            arg_cumsum,
            arg_stids,
            arg_sweights,
            i32_M,
            i32_max_m_blocks,
            arg_out,
            value_attrs={"rocdl.waves_per_eu": waves_per_eu} if waves_per_eu else None,
        ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

    if enable_bias:

        @flyc.kernel(name=f"{_name}_bias", known_block_size=[256, 1, 1])
        def gemm2_kernel_bias(
            arg_a: fx.Int64,
            arg_bq: fx.Int64,
            arg_bscale: fx.Int64,
            arg_eids: fx.Int64,
            arg_cumsum: fx.Int64,
            arg_stids: fx.Int64,
            arg_sweights: fx.Int64,
            i32_M: fx.Int32,
            i32_max_m_blocks: fx.Int32,
            arg_out: fx.Int64,
            arg_bias: fx.Int64,
        ):
            if const_expr(reuse_lds):
                lds_raw_ptr = (
                    fx.SharedAllocator()
                    .allocate(fx.Array[fx.Uint8, _lds_bytes, 16])
                    .peek()
                    .ptr
                )
            else:
                lds_raw_ptr = (
                    fx.SharedAllocator().allocate(SharedStorage).peek().raw.ptr
                )
            tx_i32 = fx.Int32(gpu.thread_id("x"))
            bx_i32 = fx.Int32(gpu.block_id("x"))
            lane = tx_i32 % 64
            # v_readfirstlane keeps the wave ID scalar. FlyDSL 0.6 has no
            # public equivalent in rocdl.__all__.
            wave = rocdl.readfirstlane(T.i32, tx_i32 // 64)
            cumsum0 = _global_i32_at(arg_cumsum, fx.Int32(0))
            total_m_blocks = cumsum0 // fx.Int32(BM)
            bound = total_m_blocks * fx.Int32(_num_n_blocks)
            row_limit = i32_M
            if const_expr(use_valid_token_count):
                valid_tokens = _global_i32_at(arg_cumsum, fx.Int32(1))
                row_limit = (valid_tokens < i32_M).select(valid_tokens, i32_M)

            # Bijective XCD round-robin over valid tiles [0, bound) to balance per-XCD/HBM
            # traffic; xcd_swizzle>0 also M-group-swizzles for per-XCD L2 locality.
            _NXCD = num_xcds
            _xq = _udiv(bound, _NXCD)
            _xr = _umod(bound, _NXCD)
            _SW = xcd_swizzle

            def _xcd_np(pid):
                xc = _umod(pid, _NXCD)
                wgid = xc * _xq + fx.min(xc, _xr) + _udiv(pid, _NXCD)
                if const_expr(_SW > 0):
                    _ng = fx.Int32(_SW * _num_n_blocks)
                    group_id = wgid // _ng
                    first_pid_m = group_id * fx.Int32(_SW)
                    remaining_m = total_m_blocks - first_pid_m
                    group_size_m = fx.min(remaining_m, fx.Int32(_SW))
                    wig = wgid % _ng
                    m_block = first_pid_m + (wig % group_size_m)
                    n_block = wig // group_size_m
                    wgid = m_block * fx.Int32(_num_n_blocks) + n_block
                return wgid

            def _run_tile(tile):
                _gemm2_body_a16w4(
                    lds_raw_ptr,
                    arg_a,
                    arg_bq,
                    arg_bscale,
                    arg_eids,
                    arg_stids,
                    arg_sweights,
                    arg_out,
                    tile,
                    lane,
                    wave,
                    row_limit,
                    BM=BM,
                    TILE_N=TILE_N,
                    TILE_K=TILE_K,
                    N_OUT=N_OUT,
                    INTER=_K,
                    NE=NE,
                    b_cache_mod=b_cache_mod,
                    w_dtype=w_dtype,
                    rocm_arch=rocm_arch,
                    use_reduce=_use_reduce,
                    topk=_topk,
                    arg_bias=arg_bias,
                )

            if const_expr(persist):
                # Persistent CU-limited grid (~NUM_CU CTAs): each CTA does tile bx_i32 then
                # strides by grid size over [0, bound); _xcd_np maps every visited index, so
                # each tile runs once (same mapping as non-persistent). Loop-top barrier
                # separates the prev tile's epilog LDS from the next tile's A-DMA.
                grid_nb = fx.Int32(gpu.grid_dim.x)
                if bx_i32 < bound:
                    _run_tile(_xcd_np(bx_i32))
                for iv in range(bx_i32 + grid_nb, bound, gpu.grid_dim.x):
                    gpu.barrier()
                    _run_tile(_xcd_np(fx.Int32(iv)))
            else:
                if bx_i32 < bound:
                    _run_tile(_xcd_np(bx_i32))

        @flyc.jit
        def launch_gemm2_bias(
            arg_a: fx.Int64,
            arg_bq: fx.Int64,
            arg_bscale: fx.Int64,
            arg_eids: fx.Int64,
            arg_cumsum: fx.Int64,
            arg_stids: fx.Int64,
            arg_sweights: fx.Int64,
            i32_M: fx.Int32,
            i32_max_m_blocks: fx.Int32,
            i32_grid: fx.Int32,
            arg_out: fx.Int64,
            arg_bias: fx.Int64,
            stream: fx.Stream,
        ):
            grid_x = fx.Int64(i32_grid)
            gemm2_kernel_bias(
                arg_a,
                arg_bq,
                arg_bscale,
                arg_eids,
                arg_cumsum,
                arg_stids,
                arg_sweights,
                i32_M,
                i32_max_m_blocks,
                arg_out,
                arg_bias,
                value_attrs=(
                    {"rocdl.waves_per_eu": waves_per_eu} if waves_per_eu else None
                ),
            ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

        return launch_gemm2_bias

    if shared_tile_n is None:
        return launch_gemm2

    SH_TN = shared_tile_n
    SH_NB = N_OUT // SH_TN
    _sh_tag = "_mxfp8" if shared_w_dtype == "fp8" else ""
    _lds_bytes_sh = max(_lds_bytes, SH_BM * SH_TK * 2 + SH_BM * SH_TN * 4)
    from aiter.jit.utils.chip_info import get_lds_capacity_bytes

    lds_capacity = get_lds_capacity_bytes(str(rocm_arch))
    if _lds_bytes_sh > lds_capacity:
        raise NotImplementedError(
            f"a16w4 gemm2 with the shared expert requires {_lds_bytes_sh} LDS bytes, "
            f"exceeding {rocm_arch} capacity {lds_capacity}"
        )

    @fx.struct
    class SharedStorageSh:
        raw: fx.Array[fx.Uint8, _lds_bytes_sh, 16]

    @flyc.kernel(
        name=f"{_name}_sh{SH_BM}x{SH_TN}x{SH_TK}{_sh_tag}", known_block_size=[256, 1, 1]
    )
    def gemm2_kernel_shared(
        arg_a: fx.Int64,
        arg_bq: fx.Int64,
        arg_bscale: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_stids: fx.Int64,
        arg_sweights: fx.Int64,
        i32_M: fx.Int32,
        i32_max_m_blocks: fx.Int32,
        arg_out: fx.Int64,
        arg_sh_a: fx.Int64,
        arg_sh_w: fx.Int64,
        arg_sh_ws: fx.Int64,
    ):
        lds_raw_ptr = fx.SharedAllocator().allocate(SharedStorageSh).peek().raw.ptr
        tx_i32 = fx.Int32(gpu.thread_id("x"))
        bx_i32 = fx.Int32(gpu.block_id("x"))
        lane = tx_i32 % 64
        wave = rocdl.readfirstlane(T.i32, tx_i32 // 64)
        cumsum0 = _global_i32_at(arg_cumsum, fx.Int32(0))
        total_m_blocks = cumsum0 // fx.Int32(BM)
        bound = total_m_blocks * fx.Int32(_num_n_blocks)
        row_limit = i32_M
        if const_expr(use_valid_token_count):
            valid_tokens = _global_i32_at(arg_cumsum, fx.Int32(1))
            row_limit = (valid_tokens < i32_M).select(valid_tokens, i32_M)
        # Work indices [0, sh_tiles) are the shared tiles. The routed tiles
        # [sh_tiles, sh_tiles + bound) follow in their usual (swizzled) order.
        sh_tiles = ((i32_M + fx.Int32(SH_BM - 1)) // fx.Int32(SH_BM)) * fx.Int32(SH_NB)
        total = sh_tiles + bound

        _NXCD = num_xcds
        _xq = _udiv(bound, _NXCD)
        _xr = _umod(bound, _NXCD)
        _SW = xcd_swizzle

        def _xcd_np(pid):
            xc = _umod(pid, _NXCD)
            wgid = xc * _xq + fx.min(xc, _xr) + _udiv(pid, _NXCD)
            if const_expr(_SW <= 0):
                return wgid
            _ng = fx.Int32(_SW * _num_n_blocks)
            group_id = wgid // _ng
            first_pid_m = group_id * fx.Int32(_SW)
            remaining_m = total_m_blocks - first_pid_m
            group_size_m = fx.min(remaining_m, fx.Int32(_SW))
            wig = wgid % _ng
            m_block = first_pid_m + (wig % group_size_m)
            n_block = wig // group_size_m
            return m_block * fx.Int32(_num_n_blocks) + n_block

        def _run_shared(tile):
            _gemm2_body_a16w4(
                lds_raw_ptr,
                arg_sh_a,
                arg_sh_w,
                arg_sh_ws,
                arg_eids,
                arg_stids,
                arg_sweights,
                arg_out,
                tile,
                lane,
                wave,
                row_limit,
                BM=SH_BM,
                TILE_N=SH_TN,
                TILE_K=SH_TK,
                N_OUT=N_OUT,
                INTER=_K,
                NE=1,
                b_cache_mod=b_cache_mod,
                w_dtype=shared_w_dtype,
                rocm_arch=rocm_arch,
                dense=True,
                a_rows=i32_M,
            )

        def _run_tile(tile):
            _gemm2_body_a16w4(
                lds_raw_ptr,
                arg_a,
                arg_bq,
                arg_bscale,
                arg_eids,
                arg_stids,
                arg_sweights,
                arg_out,
                tile,
                lane,
                wave,
                row_limit,
                BM=BM,
                TILE_N=TILE_N,
                TILE_K=TILE_K,
                N_OUT=N_OUT,
                INTER=_K,
                NE=NE,
                b_cache_mod=b_cache_mod,
                w_dtype=w_dtype,
                rocm_arch=rocm_arch,
                use_reduce=_use_reduce,
                topk=_topk,
            )

        if const_expr(persist):
            grid_nb = fx.Int32(gpu.grid_dim.x)
            if bx_i32 < sh_tiles:
                _run_shared(bx_i32)
            else:
                if bx_i32 < total:
                    _run_tile(_xcd_np(bx_i32 - sh_tiles))
            for iv in range(bx_i32 + grid_nb, total, gpu.grid_dim.x):
                gpu.barrier()
                ivi = fx.Int32(iv)
                if ivi < sh_tiles:
                    _run_shared(ivi)
                else:
                    _run_tile(_xcd_np(ivi - sh_tiles))
        else:
            if bx_i32 < sh_tiles:
                _run_shared(bx_i32)
            else:
                if bx_i32 < total:
                    _run_tile(_xcd_np(bx_i32 - sh_tiles))

    @flyc.jit
    def launch_gemm2_shared(
        arg_a: fx.Int64,
        arg_bq: fx.Int64,
        arg_bscale: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_stids: fx.Int64,
        arg_sweights: fx.Int64,
        i32_M: fx.Int32,
        i32_max_m_blocks: fx.Int32,
        i32_grid: fx.Int32,
        arg_out: fx.Int64,
        arg_sh_a: fx.Int64,
        arg_sh_w: fx.Int64,
        arg_sh_ws: fx.Int64,
        stream: fx.Stream,
    ):
        grid_x = fx.Int64(i32_grid)
        gemm2_kernel_shared(
            arg_a,
            arg_bq,
            arg_bscale,
            arg_eids,
            arg_cumsum,
            arg_stids,
            arg_sweights,
            i32_M,
            i32_max_m_blocks,
            arg_out,
            arg_sh_a,
            arg_sh_w,
            arg_sh_ws,
            value_attrs={"rocdl.waves_per_eu": waves_per_eu} if waves_per_eu else None,
        ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

    return launch_gemm2_shared


def compile_single_sum(ne, subnormals):
    """Fuse Q2, W2 and the ordered sum for one token with six distinct routes.

    Each live wave owns one local route and two N16 tiles. With only one
    token, the sorted block number is also the compact intermediate row.
    Round each weighted term to BF16 before the FP32 sum, as in the
    separate reduction. The slot index recovers the original top-k order.
    """
    from ..moe_mxfp4_qrow import _quant_row

    @fx.struct
    class Tile:
        raw: fx.Array[fx.Uint8, 6 * 2304 + 6 * 128, 16]

    @flyc.kernel(
        name=f"mxfp4_w2_sum_e{ne}_sub{int(subnormals)}", known_block_size=[384, 1, 1]
    )
    def w2_sum(
        a: fx.Int64,
        b: fx.Int64,
        base: fx.Int64,
        ref: fx.Int64,
        se: fx.Int64,
        nd: fx.Int64,
        ids: fx.Int64,
        weights: fx.Int64,
        y: fx.Int64,
    ):
        start = fx.Int32(
            fx.ptrtoint(fx.SharedAllocator().allocate(Tile).peek().raw.ptr)
        )
        tmp = lds_typed_ptr(start + fx.Int32(6 * 2304), T.f32)
        t = fx.Int32(gpu.thread_id("x"))
        by_n = fx.Int32(gpu.block_id("x")) * 32
        lane = t % 64
        # Scalarize the wave ID and its expert for the buffer descriptors.
        wave = rocdl.readfirstlane(T.i32, t // 64)
        div = lane // 16
        rem = lane % 16
        live = fx.Int32(_global_i32_at(nd, fx.Int32(0))) // 16
        if t < 192:
            tmp[t] = fx.Float32(0.0)
        gpu.barrier()
        if wave < live:
            # Match the scalar SGPR base used by the regular W2 path.
            code = fx.Int32(rocdl.readfirstlane(T.i32, _raw(_global_i32_at(se, wave))))
            w = make_b_loader(
                b,
                base,
                K=2304,
                NE=ne,
                N_OUT=5120,
                e=code & fx.Int32(1023),
                lane_div_16=div,
                lane_mod_16=rem,
                TILE_K=256,
                w_dtype="fp4",
                b_cache_mod=2,
                rocm_arch="gfx942",
                a_dtype="fp8",
                arg_sref=ref,
                fp8_subnormals=subnormals,
            )
            cols = [w.col(by_n, fx.Int32(j * 16)) for j in range_constexpr(2)]
            slot = fx.Int32(_global_i32_at(ids, wave * 16)) // fx.Int32(1 << 24)
            factor = fx.Float32(global_typed_ptr(weights, T.f32)[wave * 16])
            sr = [_e8m0_byte_to_f32(c.sref, fx.Int32(0)) for c in cols]
            acc = [
                fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Float32)
                for j in range_constexpr(2)
            ]
            for j in range_constexpr(2):
                acc[j].store(fx.full(4, 0.0, fx.Float32))
            mma = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fx.Float8E4M3FNUZ))

            def prefetch(kt):
                k = fx.Int32(kt * 256)
                return (
                    k,
                    [w.load_raw(k, c) for c in cols],
                    [w.load_scale_raw(k, c) for c in cols],
                )

            pending = {}
            for kt in range_constexpr(3):
                pending[kt] = prefetch(kt)
            shared = start + wave * 2304
            words = lds_typed_ptr(shared, T.i32)
            # Each wave reads only its own row until the final reduction.
            sa = _quant_row(a, shared, wave, lane, 2304, True)
            for kt in range_constexpr(9):
                if const_expr(kt + 3 < 9):
                    pending[kt + 3] = prefetch(kt + 3)
                k, raw, sc = pending.pop(kt)
                tab = [w.convert_scale(k, c, v) for c, v in zip(cols, sc)]
                for ku in range_constexpr(8):
                    idx = div * fx.Int32(8) + fx.Int32(
                        kt * 64 + (ku // 4) * 32 + (ku % 4) * 2
                    )
                    u, v = _fp8_kperm_dwords(words[idx], words[idx + 1])
                    av = fx.Vector.from_elements([_raw(u), _raw(v)], fx.Int32).bitcast(
                        fx.Float8E4M3FNUZ
                    )
                    for j in range_constexpr(2):
                        bv = w.upconvert(raw[j], ku, tab[j][ku])
                        _mma_fp8(mma, acc[j], av, bv)
            if lane < 16:
                for j in range_constexpr(2):
                    result = Vec(fx.memref_load_vec(acc[j]))
                    value = fx.Float32(result[0]) * (sa * sr[j]) * factor
                    tmp[slot * 32 + lane + 16 * j] = value.to(fx.BFloat16).to(
                        fx.Float32
                    )
        gpu.barrier()
        if t < 32:
            out = fx.Float32(0.0)
            for k in range_constexpr(6):
                out = out + fx.Float32(tmp[t + k * 32])
            global_typed_ptr(y, T.bf16)[by_n + t] = out.to(fx.BFloat16)

    @flyc.jit
    def launch(
        a: fx.Int64,
        b: fx.Int64,
        base: fx.Int64,
        ref: fx.Int64,
        se: fx.Int64,
        nd: fx.Int64,
        ids: fx.Int64,
        weights: fx.Int64,
        y: fx.Int64,
        stream: fx.Stream,
    ):
        w2_sum(a, b, base, ref, se, nd, ids, weights, y).launch(
            grid=(160, 1, 1), block=(384, 1, 1), stream=stream
        )

    return launch
