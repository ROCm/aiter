# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.aot_launch import aot_factory
from aiter.ops.flydsl.kernels.mxfp4_gemm_common import (
    global_typed_ptr,
    lds_typed_ptr,
    lds_vec_load,
)

from .utils import (
    _global_i32_at,
    _mma_bf16,
    _raw,
    _udiv,
    _umod,
    make_a_loader,
    make_b_loader,
)

# gfx950 CU count; caps the persistent gemm2 grid so high-expert launches (E896) do
# not over-launch ~max_m_blocks empty CTAs.
NUM_CU = 256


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
    weighted=True,
):
    """Unique-row store into [token*topk+slot, N] for a follow-up moe_reduce.

    Same 4-wave N-split / MFMA acc layout and BufferCopy loads/stores as
    ``_atomic_bf16_epilog``. Writes routing-weighted bf16 into LDS, remaps to
    (MLane=8, NLane=32), and buffer-stores — no atomics. Invalid/padded rows
    are skipped; every valid (token, slot) is unique so a later topk sum is
    race-free.

    ``weighted=False`` stores the raw per-route GEMM rows (no routing weight; the
    sorted weights are not read), for a consumer that applies its own per-route
    scaling (e.g. a per-expert norm before the weighted sum).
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

    packed = []
    for mr in range_constexpr(M_REPS):
        sorted_pos = m_row + fx.Int32(mr * 8) + m_lane
        packed.append(load_scalar(load_i32, stids, sorted_pos, fx.Int32))

    for i in range_constexpr(_kMChunks):
        row_base = fx.Int32(i * 16) + lane_div_16 * fx.Int32(4)
        if const_expr(weighted):
            w0 = load_scalar(load_f32, sweights, m_row + row_base, fx.Float32)
            w1 = load_scalar(
                load_f32, sweights, m_row + row_base + fx.Int32(1), fx.Float32
            )
            w2 = load_scalar(
                load_f32, sweights, m_row + row_base + fx.Int32(2), fx.Float32
            )
            w3 = load_scalar(
                load_f32, sweights, m_row + row_base + fx.Int32(3), fx.Float32
            )
        for J in range_constexpr(num_acc_n):
            col = wave * fx.Int32(_n_per_wave) + fx.Int32(J * 16) + lane_mod_16
            vec = Vec(accm[i][J])
            if const_expr(weighted):
                bf4 = Vec.from_elements(
                    [vec[0] * w0, vec[1] * w1, vec[2] * w2, vec[3] * w3],
                    fx.Float32,
                ).to(fx.BFloat16)
            else:
                bf4 = Vec.from_elements(
                    [fx.Float32(vec[v]) for v in range_constexpr(4)], fx.Float32
                ).to(fx.BFloat16)
            for v in range_constexpr(4):
                idx = (row_base + fx.Int32(v)) * fx.Int32(BN) + col
                lds_bf16[idx] = bf4[v]

    gpu.barrier()

    for mr in range_constexpr(M_REPS):
        row_in_block = fx.Int32(mr * 8) + m_lane
        token_id = packed[mr] & fx.Int32(0x00FFFFFF)
        slot = packed[mr] >> fx.Int32(24)
        if (token_id < i32_M) & (slot < fx.Int32(TOPK)):
            row_base_addr = (
                (token_id * fx.Int32(TOPK) + slot) * fx.Int32(N_OUT)
                + n_block_idx * fx.Int32(BN)
                + col_start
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
    topk=1,
    dense=False,
    a_rows=None,
    reduce_weighted=True,
    k_wave=1,
    prefetch=0,
):
    """a16w4/a16wi4/a16w16 stage2 body. K=inter_dim (contraction), N=model_dim (N_OUT).

    A = bf16 stage1 intermediate by SORTED position. W2 = mxfp4/int4/bf16 (see gemm1).
    Output = bf16 atomic-fadd (routing-weighted) scatter to [tokens, model_dim].

    ``dense=True`` is the shared-expert prologue. A is the shared bf16
    ``[a_rows, inter_dim]`` intermediate by token (a row past ``a_rows`` reads 0).
    ``arg_bq`` is the W2 of that expert. Each row adds into its token at weight 1.0.

    ``k_wave`` (1, 2 or 4; reduce epilog only): the 4 waves are (4/k_wave) N-waves x
    k_wave K-waves as in gemm1 (each K-wave owns a K/k_wave slice and its own A-LDS
    region). After the K loop the partials are reduce-scattered through LDS so that
    wave w holds the full sum of the w-th quarter of TILE_N, which is the layout the
    epilogues expect. ``prefetch=P>=1``: gemm1's VGPR-staged deep pipeline (A and raw
    B/B-scale dwords of tiles kt+1..kt+P in flight, A-LDS double-buffered, e8m0 decoded
    at consumption); ``prefetch=0`` is the original load/barrier/compute loop. Both keep
    the per-element arithmetic (same MFMA chain per K-slice; k_wave>1 sums the K-slice
    partials in f32 in a fixed order).
    """
    _is_gfx942 = str(rocm_arch).startswith("gfx942")
    elem_bytes = 2
    KH_TILE_BYTES = TILE_K * elem_bytes
    LDS_STRIDE = TILE_K
    K = INTER
    m_repeat = BM // 16
    k_unroll = KH_TILE_BYTES // 64
    # Wave partition (4/k_wave) N-waves x k_wave K-waves; k_wave=1: 4 waves split
    # TILE_N (TILE_N/4 each, matches the epilogs' wave-split).
    num_n_waves = 4 // k_wave
    if const_expr(k_wave > 1):
        wave_n_id = wave % fx.Int32(num_n_waves)
        wave_k_id = rocdl.readfirstlane(T.i32, wave // fx.Int32(num_n_waves))
    else:
        wave_n_id = wave
        wave_k_id = fx.Int32(0)
    _n_per_wave = TILE_N // num_n_waves
    num_acc_n = _n_per_wave // 16
    # Epilog view: wave w owns TILE_N/4 columns = num_acc_n // k_wave acc tiles.
    _epi_acc_n = (TILE_N // 4) // 16
    klen = K // k_wave
    K_TILES_TOTAL = klen // TILE_K
    k_blocks16 = KH_TILE_BYTES // 16
    _num_n_blocks = N_OUT // TILE_N
    _PIPE = prefetch >= 1 and K_TILES_TOTAL > 1
    _depth = min(prefetch, K_TILES_TOTAL) if _PIPE else 0
    A_LDS_STAGES = 2 if _PIPE else 1
    A_SLOT_BYTES = BM * KH_TILE_BYTES
    _A_GRP_BYTES = A_LDS_STAGES * A_SLOT_BYTES
    a_load_threads = num_n_waves * 64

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
    m_row = m_block_idx * fx.Int32(BM)  # first sorted row of this m-block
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
    )

    # ---- A path (shared with gemm1, see utils.make_a_loader) -------------------
    # A row = SORTED position m_row + row_local; the whole block (256 threads) stages one
    # BM x TILE_K tile. stage2 has a single unslotted A region and XOR-swizzles it to
    # kill LDS bank conflicts.
    c_k_div4 = (K * elem_bytes) // 4
    # k_wave>1 / pipelined: per-K-group region of A_LDS_STAGES slots (gemm1 layout).
    if const_expr(k_wave > 1 or _PIPE):
        k_grp_base_bytes = wave_k_id * fx.Int32(_A_GRP_BYTES)
    else:
        k_grp_base_bytes = None
    a_loader = make_a_loader(
        lds_raw_ptr,
        num_i32=k_wave * A_LDS_STAGES * BM * LDS_STRIDE // 2,
        BM=BM,
        TILE_K=TILE_K,
        KH_TILE_BYTES=KH_TILE_BYTES,
        k_blocks16=k_blocks16,
        lane_div_16=lane_div_16,
        lane_mod_16=lane_mod_16,
        swizzle=True,
        a_ptr=arg_a,
        a_num_bytes=(
            fx.Int64(a_rows) * fx.Int64(c_k_div4) * 4
            if const_expr(dense)
            else fx.Int64(0xFFFFFFFF)
        ),
        a_load_threads=a_load_threads,
        row_base_dwords=lambda row_local: (m_row + row_local) * fx.Int32(c_k_div4),
        dma_cache_mod=b_cache_mod,
        # The pipeline stages A through VGPRs (per-register vmcnt tracking; see gemm1).
        dma_via_vgpr=_is_gfx942 or _PIPE,
        k_grp_base_bytes=k_grp_base_bytes,
        A_SLOT_BYTES=A_SLOT_BYTES,
    )

    # ---- N-column addressing (W2 cols of model_dim; wave owns _n_per_wave) ------
    n_tile_base = wave_n_id * fx.Int32(_n_per_wave)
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
    if const_expr(_is_gfx942):
        mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 16, fx.BFloat16))
    else:
        mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fx.BFloat16))

    _mma = functools.partial(_mma_bf16, mma_atom, _is_gfx942)

    if const_expr(k_wave > 1):
        k_base = wave_k_id * fx.Int32(klen)
    else:
        k_base = fx.Int32(0)

    if const_expr(not _PIPE):
        for kt in range_constexpr(K_TILES_TOTAL):
            base_k = k_base + fx.Int32(kt * TILE_K)
            a_loader.store_tile(base_k, slot=0)
            b_raw = [b_loader.load_raw(base_k, c) for c in cols]
            b_sc = [b_loader.load_scale(base_k, c) for c in cols]
            gpu.barrier()
            for ni in range_constexpr(num_acc_n):
                for ku in range_constexpr(k_unroll):
                    bb = b_loader.upconvert(b_raw[ni], ku, b_sc[ni][ku])
                    for mi in range_constexpr(m_repeat):
                        a8 = a_loader.load(mi, ku, slot=0)
                        _mma(accm[mi][ni], a8, bb)
            gpu.barrier()
    else:
        # gemm1's deep pipeline (prefetch=P): A tiles kt+1..kt+P as gmem->VGPR loads
        # (committed to the free LDS slot after this tile's MFMAs), raw B/B-scale
        # dwords of the same tiles in flight; e8m0 decoded when consumed.
        def issue_b_tile(base_k):
            sc = [b_loader.load_scale_raw(base_k, c) for c in cols]
            raw = [b_loader.load_raw(base_k, c) for c in cols]
            return base_k, raw, sc

        def compute_tile(tile, slot):
            base_k, raw, sc = tile
            scales = [b_loader.convert_scale(base_k, c, r) for c, r in zip(cols, sc)]
            a_frags = [
                [a_loader.load(mi, ku, slot=slot) for ku in range_constexpr(k_unroll)]
                for mi in range_constexpr(m_repeat)
            ]
            for ni in range_constexpr(num_acc_n):
                for ku in range_constexpr(k_unroll):
                    bb = b_loader.upconvert(raw[ni], ku, scales[ni][ku])
                    for mi in range_constexpr(m_repeat):
                        _mma(accm[mi][ni], a_frags[mi][ku], bb)

        a_loader.store_tile(k_base, slot=0)
        a_inflight = {}
        b_inflight = {}
        for pk in range_constexpr(1, _depth):
            a_inflight[pk] = a_loader.issue_tile(k_base + fx.Int32(pk * TILE_K))
        for pk in range_constexpr(_depth):
            b_inflight[pk] = issue_b_tile(k_base + fx.Int32(pk * TILE_K))
        for kt in range_constexpr(K_TILES_TOTAL):
            cur_slot = kt % A_LDS_STAGES
            rocdl.s_waitcnt(lgkmcnt=0)
            gpu.barrier()  # A(kt) committed by every wave before ds_read
            nxt = kt + _depth
            if const_expr(nxt < K_TILES_TOTAL):
                a_inflight[nxt] = a_loader.issue_tile(k_base + fx.Int32(nxt * TILE_K))
                b_inflight[nxt] = issue_b_tile(k_base + fx.Int32(nxt * TILE_K))
            compute_tile(b_inflight.pop(kt), cur_slot)
            if const_expr(kt + 1 < K_TILES_TOTAL):
                # Slot (kt+1)%2 was last read in iteration kt-1, before this barrier.
                a_loader.commit_tile(
                    a_inflight.pop(kt + 1), slot=(kt + 1) % A_LDS_STAGES
                )

    gpu.barrier()
    lds_acc_base_i32 = fx.Int32(fx.ptrtoint(lds_raw_ptr))
    if const_expr(k_wave > 1):
        # Reduce-scatter of the K-slice partials (gemm1's flat per-wave layout: wave p
        # stores acc slot ai = mi*num_acc_n + ni as vec4 f32 at
        # p*grp_stride + ai*256 + lane*4). Wave w then owns epilog columns
        # [w*TILE_N/4, (w+1)*TILE_N/4): those are N-wave w // k_wave's local acc tiles
        # (w % k_wave)*_epi_acc_n + J, summed over the k_wave K-waves
        # g*num_n_waves + w // k_wave in fixed order g = 0..k_wave-1.
        nm = num_acc_n * m_repeat
        grp_stride = 64 * nm * 4
        lds_scr = lds_typed_ptr(lds_acc_base_i32, T.f32)
        my_base = wave * fx.Int32(grp_stride) + lane * fx.Int32(4)
        for ai in range_constexpr(nm):
            v = Vec(fx.memref_load_vec(accm[ai // num_acc_n][ai % num_acc_n]))
            sidx = my_base + fx.Int32(ai * 64 * 4)
            for vv in range_constexpr(4):
                lds_scr[sidx + fx.Int32(vv)] = fx.Float32(v[vv])
        gpu.barrier()
        src_n_wave = wave // fx.Int32(k_wave)
        ni_base = (wave % fx.Int32(k_wave)) * fx.Int32(_epi_acc_n)
        accm_v = []
        for mi in range_constexpr(m_repeat):
            row = []
            for J in range_constexpr(_epi_acc_n):
                ai = fx.Int32(mi * num_acc_n) + ni_base + fx.Int32(J)
                ai_off = ai * fx.Int32(64 * 4) + lane * fx.Int32(4)
                acc_sum = None
                for g in range_constexpr(k_wave):
                    peer = fx.Int32(g * num_n_waves) + src_n_wave
                    pidx = peer * fx.Int32(grp_stride) + ai_off
                    pv = Vec(
                        lds_vec_load(
                            lds_acc_base_i32,
                            pidx * fx.Int32(4),
                            Vec.make_type(4, fx.Float32),
                            fx.Float32,
                            align=16,
                        )
                    )
                    if acc_sum is None:
                        acc_sum = pv
                    else:
                        acc_sum = Vec.from_elements(
                            [acc_sum[vv] + pv[vv] for vv in range_constexpr(4)],
                            fx.Float32,
                        )
                row.append(acc_sum.ir_value())
            accm_v.append(row)
        gpu.barrier()  # scratch reads done before the epilog reuses the LDS
    else:
        accm_v = [
            [accm[i][J].load().ir_value() for J in range(num_acc_n)]
            for i in range(m_repeat)
        ]
    if const_expr(use_reduce):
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
            reduce_weighted,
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


def gemm2_a16w4_grid(BM, *, N_OUT, TILE_N, max_m_blocks, persist=False, shared_tiles=0):
    """Flattened launch grid for a16w4 gemm2.

    Non-persistent (default): one CTA per (m-block x n-block) tile over padded
    ``max_m_blocks``. Persistent: cap to ``min(total_work, NUM_CU)`` CTAs (only when
    padded work > ``NUM_CU*4``); each CTA loops over its real work-tiles.
    ``shared_tiles`` adds the shared-expert tiles (``a16w4_shared_tiles``).
    """
    total_work = int(max_m_blocks) * (N_OUT // TILE_N) + int(shared_tiles)
    if persist and total_work > NUM_CU * 4:
        return min(total_work, NUM_CU)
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
    reduce_weighted=True,
    k_wave=1,
    prefetch=0,
):
    """a16w4/a16wi4/a16w16 (bf16 intermediate A x mxfp4/int4/bf16 W2) stage2 builder.

    N_OUT = model_dim (down-proj output). D_INTER = inter_dim (contraction).
    ``epilog="atomic"``: routing-weighted scatter into [tokens, model_dim].
    ``epilog="reduce"``: unique [token*topk+slot, N] rows (caller runs moe_reduce).
    ``reduce_weighted=False`` (reduce only): the rows are the raw per-route GEMM
    output, no routing weight applied and the sorted weights are not read.
    ``k_wave`` (1, 2, 4; mxfp4 reduce epilog, no shared expert) splits K across the
    waves with an LDS reduce-scatter before the epilog; ``prefetch=P>=1`` (mxfp4)
    pipelines the K loop P tiles deep (see ``_gemm2_body_a16w4``; 0 = unpipelined).
    ``use_valid_token_count`` (atomic only): bound scatter rows by
    min(cumsum[1], M) -- a LocalToken sort pads with token id = real count, which
    is still < M when M is a padded (cudagraph) row count.

    The epilog stages its f32 scratch at LDS offset 0, over the A tile, after the
    K-loop barrier. ``reuse_lds`` sizes the atomic-epilog LDS to that overlap,
    max(A tile, f32 scratch), instead of their sum; the code and the result are the
    same, only the occupancy changes. ``None`` (the default) does so on gfx942 for
    fp4 W2 with the atomic epilog and no shared expert, when it fits the LDS;
    ``True`` requires it (gfx942 fp4 atomic only); ``False`` keeps the sum.

    ``xcd_swizzle`` (>0) bijectively round-robins the launch index across the 8 XCDs to
    balance per-XCD/HBM traffic (gemm2 is HBM-bound), + optional M-group swizzle for
    per-XCD L2 locality (group = xcd_swizzle m-blocks).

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
    _use_reduce = epilog == "reduce"
    if not reduce_weighted and not _use_reduce:
        raise ValueError("reduce_weighted=False needs epilog='reduce'")
    assert k_wave in (1, 2, 4), f"k_wave must be 1, 2 or 4, got {k_wave}"
    assert 0 <= prefetch <= 4, f"prefetch must be in 0..4, got {prefetch}"
    if (k_wave > 1 or prefetch) and (
        w_dtype != "fp4" or shared_tile_n is not None or reuse_lds
    ):
        raise NotImplementedError(
            "k_wave>1 / prefetch are mxfp4 only, without the shared expert or LDS reuse"
        )
    if k_wave > 1 and not _use_reduce:
        raise NotImplementedError("k_wave>1 needs epilog='reduce'")
    if k_wave > 1 and D_INTER % (k_wave * TILE_K):
        raise ValueError(
            f"D_INTER must be a multiple of k_wave*TILE_K, got {D_INTER}, "
            f"k_wave={k_wave}, TILE_K={TILE_K}"
        )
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
    KH_TILE_BYTES = TILE_K * 2

    _klen_tiles = (D_INTER // k_wave) // TILE_K
    _a_stages = 2 if (prefetch >= 1 and _klen_tiles > 1) else 1
    _a_bytes = k_wave * _a_stages * BM * KH_TILE_BYTES
    # k_wave reduce-scatter scratch: 4 waves x 64 lanes x (num_acc_n*m_repeat) vec4 f32.
    _kw_scratch = (
        4 * 64 * ((TILE_N // (4 // k_wave)) // 16) * (BM // 16) * 16
        if k_wave > 1
        else 0
    )
    _a_bytes = max(_a_bytes, _kw_scratch)
    _reuse_bytes = max(_a_bytes, BM * TILE_N * 4)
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

    if shared_tile_n is not None:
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
    _name = f"gemm2_a16w4{_wd_tag}_port_ne{NE}_h{N_OUT}_i{_K}_bm{BM}_tn{TILE_N}"
    if reuse_lds and not _use_reduce:
        _name += "_ldsreuse"
    if b_cache_mod != 2:
        _name += f"_bcm{b_cache_mod}"
    if xcd_swizzle > 0:
        _name += f"_xcd{xcd_swizzle}"
    if waves_per_eu:
        _name += f"_w{waves_per_eu}"
    if persist:
        _name += "_persist"
    if _use_reduce:
        _name += f"_reduce_tk{_topk}"
        if not reduce_weighted:
            _name += "_unw"
    if use_valid_token_count:
        _name += "_valid_tokens"
    if k_wave > 1:
        _name += f"_kw{k_wave}"
    if prefetch:
        _name += f"_pf{prefetch}"

    @fx.struct
    class SharedStorage:
        raw: fx.Array[fx.Uint8, _lds_bytes, 16]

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
        _NXCD = 8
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
                reduce_weighted=reduce_weighted,
                k_wave=k_wave,
                prefetch=prefetch,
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

        _NXCD = 8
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
