# SPDX-License-Identifier: MIT
"""GEMM2 core with a compile-time unrolled K loop (fp8 or fp4 A, fp4 or fp8 B)."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir as _ir
from flydsl._mlir.dialects import llvm
from flydsl.experimental.register_allocation.rocdl import VGPR32
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr.typing import Float4E2M1FN, Float8E4M3FN, Float32, Int32, T
from flydsl.expr.typing import Vector as Vec

from ..mxfp4_gemm_common import (
    _buffer_rsrc,
    _lds_ptr3,
    _lds_swizzle_mask,
    global_typed_ptr,
    kBS_stride_k0_dw,
    lds_swizzle_mask_f8,
)
from .gemm import mma_one_j, scale_mma_atoms, scale_view


def a2_scale_lds_rounds(BM, INTER_MAX, NW):
    """LDS DMA rounds (NW 1 KiB blocks each) for one unit's A scales: BM/32 chunks x INTER_MAX/256 x 256 B."""
    nbytes = (BM // 32) * (INTER_MAX // 256) * 256
    return -(-nbytes // (NW * 1024))


def a2_scale_lds_bytes(BM, INTER_MAX, NW):
    """LDS bytes the A-scale DMA of gemm2_compute_pipe(as_lds_off=...) writes."""
    return a2_scale_lds_rounds(BM, INTER_MAX, NW) * NW * 1024


@flyc.jit
def gemm2_compute_pipe(
    lds_base_i32,
    arg_ascale,
    arg_bq,
    arg_bscale,
    arg_eids,
    arg_aq,
    i32_max_m_blocks,
    bx_i32,
    lane,
    wave,
    i32_inter,
    i32_hidden,
    *,
    BM,
    BN=256,
    BK=256,
    INTER_MAX,
    aStages,
    explicit_a_row=None,
    second_a_row=None,
    eids_stride=1,
    NW=4,
    a_dtype="fp8",
    b_stages=3,
    ready_fn=None,
    tail_fn=None,
    done_fn=None,
    as_lds_off=None,
    w2_nt=False,
    cache_w2=None,
    a_look=0,
    n_split=False,
    expert=None,
    a_aux=0,
    b_dtype="fp4",
    b_hring=0,
    pin_first_a=False,
):
    """gemm2_compute_v2 with the K loop unrolled at compile time (K = INTER_MAX).

    B and its scales rotate through ``b_stages`` register stages without
    loop-carried copies, so a K step waits only for its own stage instead of
    vmcnt(0). A keeps an LDS DMA ring of aStages slots (aStages-1 steps ahead) but issues the
    DMA and the ds_reads with per-slot alias scopes and a bare s_barrier, so LLVM
    does not wait for every outstanding LDS DMA before reading one slot. The
    caller must not issue A loads itself.

    ready_fn: called after the W2 prologue loads are issued and before anything
    that reads the unit's h1 rows (A and A scales). W2 does not depend on
    Stage1, so its first stages are in flight during the caller's group-ready
    wait. ready_fn must end in a CTA barrier; it may return a callable, run
    after the A prologue is issued (work that may wait on its own loads).
    tail_fn: called a few K steps before the end (after that step's loads);
    done_fn: called after the closing vmcnt(0), before the closing barrier.
    The caller uses them to fetch the next ticket during this unit.
    as_lds_off (required): byte offset of an LDS region (a2_scale_lds_bytes)
    that takes the unit's A scales in one LDS DMA with the A prologue; each K
    step then reads its scale words from LDS instead of a global load per wave
    and step. The region must lie past the A ring and may overlap the
    epilogue's slab.
    w2_nt: stream W2 non-temporally (SLC): for units whose expert has one
    m-block, its W2 slice is read once and should not evict reused h1 rows.
    cache_w2 (None, or a wave-uniform runtime bool; fp4 W2 without the half
    ring): when true this unit's W2 payload loads are cacheable instead of
    non-temporal (same addresses, order and values), for units whose expert
    has another m-block that reads the same W2 slice.
    A (and A-scale) LDS DMA are async copies, one asyncmark group per K tile; a
    K step waits with wait_asyncmark + barrier (no volatile LDS probe +
    lgkmcnt(0)) and reads its A fragments before issuing the next DMA / W2
    loads.
    a_look: >0 runs the MFMAs A-fragment-major (16-row chunk, K half) and reads
    each A fragment ``a_look`` fragments ahead of its MFMAs instead of all of
    the step's fragments up front: a_look + 1 fragments (8 VGPRs each for fp8)
    are live instead of BM/16 * 2. Every accumulator still sees its K halves in
    the same order, so results are bitwise identical.
    A ds_read addresses are one per-lane VGPR per (K half, 64-byte half) plus a
    constant slot/chunk offset that fits the ds_read offset field (otherwise
    LLVM re-adds slot and column parts with a v_add per read). W2 loads take
    the wave-uniform row/K offset in soffset and share one lane voffset VGPR.
    n_split (NW=8, BN=128; g2_tail half units): all eight
    waves share ONE n_block, 16 columns per wave (one MFMA column block, the
    J = wave % 2 block of the 32-column scale group wave // 2), so a unit reads
    half the W2 bytes of an n_block pair. The wave's B-scale word is shifted
    right by 8 * (wave % 2) so the MFMA's even scale byte select picks the
    same E8M0 byte the paired path uses: every output element sees the same A,
    B, scales and K order, so results are bitwise those of the paired path.
    expert (wave-uniform i32): the expert of the unit instead of the
    ``arg_eids`` load (shared experts). a_aux: cache-policy bits of the A and
    A-scale LDS DMA (16 = sc1, device scope: shared-expert h1 written
    write-through by another XCD in the same launch); 0 keeps the routed code.
    b_dtype "fp8" (shared experts' MXFP8 W2, laid out by shuffle_weight(16, 16)
    like W1): a B fragment is 8 dwords, two 16-byte reads, K bytes [16g, +16)
    and [64 + 16g, +16) of lane group g as the FP8 A fragment (512 bytes per
    32 K bytes of 16 columns); the 1x32 E8M0 B
    scales keep their layout. "fp4" keeps the routed code.
    b_hring > 0 (needs a_look > 0): B (and its scales) run through a ring of
    b_hring K-half slots instead of b_stages whole-step stages. The MFMAs run
    K-half major, and half h + b_hring is issued right after the MFMAs of
    half h, so B lands b_hring - 1 halves ahead with the VGPRs of b_hring / 2
    whole stages (4: 1.5 steps instead of 1). Every accumulator still sees its
    K halves in the same order: results are bitwise those of b_hring = 0.
    """
    assert a_dtype in ("fp8", "fp4") and BK == 256 and BM >= 16 and NW in (4, 8)
    assert aStages >= 2 and b_stages >= 2 and as_lds_off is not None
    assert b_dtype in ("fp4", "fp8") and (b_dtype == "fp4" or not n_split)
    HR = int(b_hring)
    is_f8_b = b_dtype == "fp8"
    is_f8_a = a_dtype == "fp8"
    a_pack = 1 if is_f8_a else 2
    A_AHEAD = aStages - 1  # A DMA runs this many K steps ahead
    if const_expr(n_split):
        assert NW == 8 and BN == 128
        # Opaque per-unit zero (bx_i32 >= 0): the half body's lane/wave
        # addresses stay per-unit values. As loop invariants MachineLICM hoists
        # them to kernel entry, live across the full-unit K loops (t256..1024:
        # 36..136 VGPR spills, scratch inside the K loop; t128 +26 VGPR).
        _opq = (bx_i32 < fx.Int32(0)).select(bx_i32, fx.Int32(0))
        lane = lane + _opq
        wave = wave + _opq
    wave_c = wave % fx.Int32(4) if (NW == 8 and not n_split) else wave
    WN = BN // 8 if n_split else BN // 4  # columns per wave
    KH_TILE_A = BK // a_pack  # A bytes per row and K tile: 256 (fp8) / 128 (fp4)
    lanes_per_row = KH_TILE_A // 16  # one LDS DMA moves 64 lanes x 16 B
    rows_per_call = 64 // lanes_per_row  # 4 (fp8) / 8 (fp4) rows per DMA
    # With more waves than row groups (fp4 BM32: 4 groups, 8 waves) wave w and
    # w + A_NW load the same rows into the same LDS bytes: the duplicate DMA carries
    # identical data, and every wave waits for its own DMA before the step barrier.
    # (Guarding the DMA with a runtime "if wave < A_NW" here gave wrong results.)
    A_NW = min(NW, BM // rows_per_call)
    wave_a = (
        wave % fx.Int32(A_NW) if A_NW < NW else wave
    )  # this wave's A row group owner
    banks = 1 if second_a_row is None else 2
    bank_rows = BM // banks
    rows_per_wave = bank_rows // A_NW
    assert rows_per_wave % rows_per_call == 0
    n_row_groups = rows_per_wave // rows_per_call
    kMChunks = BM // 16
    kHalves = BK // 128
    numAccN = WN // 16
    nPairs = max(1, numAccN // 2)
    kScaleSubBlocks = (kMChunks + 1) // 2
    slot_bytes = BM * KH_TILE_A
    K_TILES = INTER_MAX // BK
    K_rt = fx.Int32(i32_inter)
    K_BYTES = K_rt // fx.Int32(a_pack)  # A row stride bytes
    kc_rt = K_rt // 256
    kAS_per_chunk_dw = kc_rt * 64
    kBS_stride_n0_dw = kc_rt * 64
    N_OUT_rt = fx.Int32(i32_hidden)
    kbs_per_expert_dw = (N_OUT_rt // 32) * kBS_stride_n0_dw
    num_n_blocks = N_OUT_rt // fx.Int32(BN)
    KH4 = K_rt // 8
    K_SCALE_CHUNKS_MAX = INTER_MAX // 256

    m_block_idx = bx_i32 // num_n_blocks
    n_block_idx = bx_i32 - m_block_idx * num_n_blocks
    if const_expr(expert is None):
        eids_ptr = global_typed_ptr(arg_eids, T.i32)
        e_idx = m_block_idx if eids_stride == 1 else m_block_idx * fx.Int32(eids_stride)
        e = rocdl.readfirstlane(T.i32, eids_ptr[e_idx])
    else:
        e = expert
    m_row = m_block_idx * BM
    a_row = m_row if explicit_a_row is None else fx.Int32(explicit_a_row)
    lane_div_16 = lane // 16
    lane_mod_16 = lane % 16
    mma_atoms = scale_mma_atoms(a_dtype)
    if const_expr(is_f8_b):
        mma_atoms = {
            (osa, osb): fx.make_mma_atom(
                fx.rocdl.cdna4.MFMA_Scale(
                    16,
                    16,
                    128,
                    Float8E4M3FN if is_f8_a else Float4E2M1FN,
                    Float8E4M3FN,
                    opsel_a=osa,
                    opsel_b=osb,
                )
            )
            for osa in range(4)
            for osb in range(4)
        }
    # Scope aStages: the A-scale region (as_lds_off), disjoint from every A slot.
    n_scopes = aStages + 1

    _dom = '#llvm.alias_scope_domain<id = distinct[0]<>, description = "gmm2_lds">'
    _sc = _ir.ArrayAttr(
        _ir.Attribute.parse(
            "["
            + ", ".join(
                f"#llvm.alias_scope<id = distinct[{i + 1}]<>, domain = {_dom}>"
                for i in range(n_scopes)
            )
            + "]"
        )
    )
    _scopes = [_sc[i] for i in range(n_scopes)]

    def _scope_attrs(idx):
        return {
            "alias_scopes": _ir.ArrayAttr.get([_scopes[idx]]),
            "noalias_scopes": _ir.ArrayAttr.get(
                [_scopes[j] for j in range(n_scopes) if j != idx]
            ),
        }

    def _swz(row):
        return (
            lds_swizzle_mask_f8(row, KH_TILE_A) if is_f8_a else _lds_swizzle_mask(row)
        )

    def _lds_dma(rsrc, lds_ptr, voff, soff, scope):
        # 16 B per lane. Raw ops: the LDS-DMA copy atoms take no alias scope
        # / cache policy. Async: completion only through asyncmark / wait_asyncmark.
        rocdl.raw_ptr_buffer_load_async_lds(
            rsrc,
            lds_ptr,
            fx.Int32(16).ir_value(),
            fx.Int32(voff).ir_value(),
            fx.Int32(soff).ir_value(),
            fx.Int32(0).ir_value(),
            aux=_ir.IntegerAttr.get(_ir.IntegerType.get_signless(32), int(a_aux)),
        )

    # A: one buffer descriptor per unit; one LDS DMA moves 64 lanes x 16 B.
    a_rsrc = _buffer_rsrc(
        fx.Int64(arg_aq) + fx.Int64(a_row) * fx.Int64(K_BYTES),
        fx.Int64(bank_rows) * fx.Int64(K_BYTES),
    )
    if const_expr(banks == 2):
        second_rsrc = _buffer_rsrc(
            fx.Int64(arg_aq) + fx.Int64(second_a_row) * fx.Int64(K_BYTES),
            fx.Int64(bank_rows) * fx.Int64(K_BYTES),
        )
    a_lane_row = lane // fx.Int32(lanes_per_row)
    a_lane_col = (lane % fx.Int32(lanes_per_row)) * fx.Int32(16)
    a_voff = []
    for g in range_constexpr(n_row_groups):
        tile_row = (
            wave_a * fx.Int32(rows_per_wave) + fx.Int32(g * rows_per_call) + a_lane_row
        )
        a_voff.append((a_lane_col ^ _swz(tile_row)) + tile_row * K_BYTES)

    def issue_a(kt):
        slot = kt % aStages
        for g in range_constexpr(n_row_groups):
            lds_off = fx.Int32(slot * slot_bytes) + (
                wave_a * fx.Int32(rows_per_wave) + fx.Int32(g * rows_per_call)
            ) * fx.Int32(KH_TILE_A)
            _lds_dma(
                a_rsrc,
                _lds_ptr3(lds_base_i32, lds_off),
                a_voff[g],
                fx.Int32(kt * KH_TILE_A),
                slot,
            )
            if const_expr(banks == 2):
                _lds_dma(
                    second_rsrc,
                    _lds_ptr3(lds_base_i32, lds_off + fx.Int32(bank_rows * KH_TILE_A)),
                    a_voff[g],
                    fx.Int32(kt * KH_TILE_A),
                    slot,
                )

    a_mask = _swz(lane_mod_16)
    A_NDW = 8 if is_f8_a else 4  # dwords of one 16x128-K A fragment per lane
    a_frags = [
        [fx.make_rmem_tensor(A_NDW, Int32) for _ in range_constexpr(kHalves)]
        for _ in range_constexpr(kMChunks)
    ]

    A_KCOL = 128 if is_f8_a else 64  # A bytes per row and K half
    A_NH = 2 if is_f8_a else 1  # 16-byte reads per fragment (64-byte halves)
    # Per-lane part of each (K half, 64-byte half) read address, hoisted
    # once; the slot and 16-row chunk offsets are added as constants.
    a_rd_lane = [
        [
            lds_base_i32
            + lane_mod_16 * fx.Int32(KH_TILE_A)
            + ((lane_div_16 * fx.Int32(16) + fx.Int32(k * A_KCOL + h * 64)) ^ a_mask)
            for h in range_constexpr(A_NH)
        ]
        for k in range_constexpr(kHalves)
    ]

    def _a_rd_ptr(slot, i, k, h):
        return _lds_ptr3(
            a_rd_lane[k][h], fx.Int32(slot * slot_bytes + i * 16 * KH_TILE_A)
        )

    def read_a_frag(kt, i, k):
        slot = kt % aStages
        parts = [
            Vec(
                llvm.LoadOp(
                    Vec.make_type(4, fx.Int32),
                    _a_rd_ptr(slot, i, k, h),
                    alignment=16,
                    **_scope_attrs(slot),
                ).result
            )
            for h in range_constexpr(A_NH)
        ]
        if const_expr(A_NH == 1):
            frag = parts[0]
            if const_expr(pin_first_a and i == 0 and k == 0):
                # One short-lived 128-bit fragment per K step. Leave the
                # lookahead fragments and B ring to the register allocator.
                frag = VGPR32[32:36](frag)
            a_frags[i][k].store(frag)
        else:
            a_frags[i][k].store(
                Vec.from_elements(
                    [parts[0][j] for j in range_constexpr(4)]
                    + [parts[1][j] for j in range_constexpr(4)],
                    fx.Int32,
                )
            )

    # A fragments in MFMA order for a_look (chunk-major, then K half; K-half
    # major with the B half ring, so a K half's B fragments die mid-step).
    if const_expr(HR > 0):
        a_groups = [(i, k) for k in range(kHalves) for i in range(kMChunks)]
    else:
        a_groups = [(i, k) for i in range(kMChunks) for k in range(kHalves)]
    A_LOOK = min(int(a_look), len(a_groups))
    assert HR == 0 or (A_LOOK > 0 and kHalves <= HR)

    def read_a(kt):
        if const_expr(A_LOOK > 0):
            for g in range_constexpr(A_LOOK):
                read_a_frag(kt, *a_groups[g])
            return
        for k in range_constexpr(kHalves):
            for i in range_constexpr(kMChunks):
                read_a_frag(kt, i, k)

    sc_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), 32)
    scale_chunk0 = a_row // 32

    # The unit's A scales (kScaleSubBlocks 32-row chunks x every K chunk,
    # contiguous in memory) go to LDS in whole rounds of NW 1 KiB blocks;
    # bytes past the real extent read as zero (buffer bounds).
    as_rounds = a2_scale_lds_rounds(max(32, bank_rows), INTER_MAX, NW)
    as_rsrc = _buffer_rsrc(
        fx.Int64(arg_ascale) + fx.Int64(scale_chunk0 * kAS_per_chunk_dw) * fx.Int64(4),
        fx.Int64(max(1, bank_rows // 32)) * fx.Int64(kAS_per_chunk_dw) * fx.Int64(4),
    )
    if const_expr(banks == 2):
        second_as = _buffer_rsrc(
            fx.Int64(arg_ascale)
            + fx.Int64(second_a_row // 32 * kAS_per_chunk_dw) * fx.Int64(4),
            fx.Int64(bank_rows // 32) * fx.Int64(kAS_per_chunk_dw) * fx.Int64(4),
        )
    as_sub_bytes = kAS_per_chunk_dw * fx.Int32(4)

    def issue_a_scales():
        for r in range_constexpr(as_rounds):
            blk_off = (fx.Int32(r * NW) + wave) * fx.Int32(1024)
            # Raw LDS DMA: fx.copy's LDS-DMA atom is not async and takes no
            # cache policy (same reason as issue_a).
            _lds_dma(
                as_rsrc,
                _lds_ptr3(lds_base_i32, fx.Int32(as_lds_off) + blk_off),
                blk_off + lane * fx.Int32(16),
                fx.Int32(0),
                aStages,
            )
            if const_expr(banks == 2):
                _lds_dma(
                    second_as,
                    _lds_ptr3(
                        lds_base_i32,
                        fx.Int32(as_lds_off + as_rounds * NW * 1024) + blk_off,
                    ),
                    blk_off + lane * fx.Int32(16),
                    fx.Int32(0),
                    aStages,
                )

    def read_a_scales(kt):
        out = []
        for sub in range_constexpr(kScaleSubBlocks):
            off = (
                fx.Int32(as_lds_off)
                + (fx.Int32(kt * 64) + lane) * fx.Int32(4)
                + fx.Int32(sub) * as_sub_bytes
            )
            if const_expr(banks == 2 and sub >= bank_rows // 32):
                off = (
                    off
                    + fx.Int32(as_rounds * NW * 1024)
                    - fx.Int32(bank_rows // 32) * as_sub_bytes
                )
            out.append(
                Vec(
                    llvm.LoadOp(
                        Vec.make_type(1, fx.Int32),
                        _lds_ptr3(lds_base_i32, off),
                        alignment=4,
                        **_scope_attrs(aStages),
                    ).result
                )[0]
            )
        return out

    # B: the per-lane offset in 16-byte units is base + lane (lane_div_16*16 + lane_mod_16).
    bq_base16 = [
        rocdl.readfirstlane(
            T.i32,
            ((e * N_OUT_rt + n_block_idx * BN + wave_c * WN + j * 16) * KH4)
            // fx.Int32(4),
        )
        for j in range_constexpr(numAccN)
    ]
    # 16 columns per wave (n_split, or BN 64 with 4 column waves): the wave
    # owns one MFMA column block of a 32-column scale group.
    bs_odd = n_split or WN == 16
    if const_expr(bs_odd):
        # 32-column scale group of this wave's 16 columns; J parity via the shift.
        wsel = wave if n_split else wave_c
        mni_base = n_block_idx * (BN // 32) + wsel // fx.Int32(2)
        bs_shift = (wsel % fx.Int32(2)) * fx.Int32(8)
    else:
        mni_base = n_block_idx * (BN // 16 // 2) + wave_c * (BN // 64 // 2)
    bscale_views = [
        scale_view(
            arg_bscale,
            e * kbs_per_expert_dw + (mni_base + mw) * kBS_stride_n0_dw,
            K_SCALE_CHUNKS_MAX,
            k0_stride_dw=kBS_stride_k0_dw,
        )
        for mw in range_constexpr(nPairs)
    ]
    sc_frag_tmpl = bscale_views[0][0, 0, 0, None]
    bq_rsrc = _buffer_rsrc(fx.Int64(arg_bq), fx.Int64(0xFFFFFFFF))
    b_lane_voff = lane * fx.Int32(16)
    if const_expr(is_f8_b):
        # fp8: as the FP8 A fragment, lane group g takes K bytes [16g, +16)
        # and [64 + 16g, +16) of each 128: K-block (32 bytes, 512 per 16
        # columns) g // 2, 16-row half g % 2, then 1024 bytes further.
        b_lane_voff = (
            (lane_div_16 // fx.Int32(2)) * fx.Int32(512)
            + (lane_div_16 % fx.Int32(2)) * fx.Int32(256)
            + lane_mod_16 * fx.Int32(16)
        )
        bq_base8 = [
            rocdl.readfirstlane(
                T.i32,
                (e * N_OUT_rt + n_block_idx * BN + wave_c * WN + j * 16) * K_rt,
            )
            for j in range_constexpr(numAccN)
        ]
    frag_tmpl = fx.make_rmem_tensor(8 if is_f8_b else 4, Int32)
    st_bq = [
        [
            [fx.make_fragment_like(frag_tmpl) for _ in range_constexpr(kHalves)]
            for _ in range_constexpr(numAccN)
        ]
        for _ in range_constexpr(b_stages)
    ]
    # B half ring (b_hring > 0): HR slots of one K half (128 K) each; half h
    # is issued right after the MFMAs of half h - HR, so with the VGPRs of
    # HR / 2 whole stages B runs HR - 1 halves ahead instead of HR / 2 - 1
    # whole steps.
    BS_ST = HR // kHalves + 2 if HR > 0 else b_stages
    if const_expr(HR > 0):
        st_bq = [
            [fx.make_fragment_like(frag_tmpl) for _ in range_constexpr(numAccN)]
            for _ in range_constexpr(HR)
        ]
    st_bs = [
        [fx.make_fragment_like(sc_frag_tmpl) for _ in range_constexpr(nPairs)]
        for _ in range_constexpr(BS_ST)
    ]

    def _load_b(j, half, kt, cacheable=False):
        # Raw buffer load: the copy atom puts the whole offset in voffset
        # (one VGPR per J and K-step pair, ~72 live at t1024); here the
        # wave-uniform part goes to soffset and every W2 load shares one
        # lane VGPR (the constant half offset folds into the imm field).
        return Vec(
            rocdl.raw_ptr_buffer_load(
                Vec.make_type(4, fx.Int32),
                bq_rsrc,
                (b_lane_voff + fx.Int32(half * 1024)).ir_value(),
                (
                    (fx.Int32(bq_base16[j]) + fx.Int32(kt * kHalves * 64))
                    * fx.Int32(16)
                ).ir_value(),
                aux=_ir.IntegerAttr.get(
                    _ir.IntegerType.get_signless(32),
                    2 if w2_nt and not cacheable else 0,
                ),
            )
        )

    def _load_b8(j, half, kt):
        # One MFMA's 128 K bytes of 16 columns = 2048 bytes; the lane group's
        # two 16-byte pieces are 1024 bytes apart (imm offsets). Raw buffer
        # load as _load_b: the column base rides soffset and the NT bit aux,
        # which the FlyDSL copy atoms do not take separately.
        parts = [
            Vec(
                rocdl.raw_ptr_buffer_load(
                    Vec.make_type(4, fx.Int32),
                    bq_rsrc,
                    (b_lane_voff + fx.Int32(half * 2048 + h * 1024)).ir_value(),
                    (fx.Int32(bq_base8[j]) + fx.Int32(kt * 4096)).ir_value(),
                    aux=_ir.IntegerAttr.get(
                        _ir.IntegerType.get_signless(32), 2 if w2_nt else 0
                    ),
                )
            )
            for h in range_constexpr(2)
        ]
        return Vec.from_elements(
            [parts[0][i] for i in range_constexpr(4)]
            + [parts[1][i] for i in range_constexpr(4)],
            fx.Int32,
        )

    N_HALVES = K_TILES * kHalves

    def issue_bh(hh):
        # One K half of B (all numAccN column blocks); half 0 also takes the
        # step's B scales.
        if const_expr(hh < N_HALVES):
            kt, half = hh // kHalves, hh % kHalves
            for j in range_constexpr(numAccN):
                if const_expr(is_f8_b):
                    st_bq[hh % HR][j].store(_load_b8(j, half, kt))
                else:
                    st_bq[hh % HR][j].store(_load_b(j, half, kt))
            if const_expr(half == 0):
                for mw in range_constexpr(nPairs):
                    fx.copy(
                        sc_copy_atom,
                        bscale_views[mw][lane_div_16, lane_mod_16, kt, None],
                        st_bs[kt % BS_ST][mw],
                    )

    def issue_payload(kt, cacheable=False):
        s = kt % b_stages
        for j in range_constexpr(numAccN):
            for half in range_constexpr(kHalves):
                if const_expr(is_f8_b):
                    st_bq[s][j][half].store(_load_b8(j, half, kt))
                else:
                    st_bq[s][j][half].store(_load_b(j, half, kt, cacheable))

    def issue_b(kt):
        s = kt % b_stages
        if const_expr(cache_w2 is not None):
            # Same loads either way; only the cache policy bit differs.
            if cache_w2:
                issue_payload(kt, True)
            else:
                issue_payload(kt)
        else:
            issue_payload(kt)
        for mw in range_constexpr(nPairs):
            fx.copy(
                sc_copy_atom,
                bscale_views[mw][lane_div_16, lane_mod_16, kt, None],
                st_bs[s][mw],
            )

    zero4 = fx.full(4, 0.0, Float32)
    c_frags = [
        [fx.make_rmem_tensor(4, Float32) for _ in range_constexpr(numAccN)]
        for _ in range_constexpr(kMChunks)
    ]
    for i in range_constexpr(kMChunks):
        for J in range_constexpr(numAccN):
            c_frags[i][J].store(zero4)

    def emit_a(kt):
        if const_expr(kt < K_TILES):
            issue_a(kt)
            rocdl.asyncmark()  # one group per K tile (A(0)'s holds the A scales)

    def emit_b(kt):
        if const_expr(kt < K_TILES and HR == 0):
            issue_b(kt)

    def b_prologue():
        if const_expr(HR > 0):
            for hh in range_constexpr(min(HR, N_HALVES)):
                issue_bh(hh)
        else:
            for kt in range_constexpr(min(b_stages - 1, K_TILES)):
                issue_b(kt)

    def emit_a_scales():
        # Before A(0): vmcnt retires in order, so the step-0 wait for A(0)
        # also covers this wave's scale DMA, and the step-0 barrier publishes
        # every wave's.
        issue_a_scales()
        rocdl.sched_barrier(0)

    if const_expr(ready_fn is None):
        emit_a_scales()
        for kt in range_constexpr(A_AHEAD):
            emit_a(kt)
        b_prologue()
    else:
        # W2 prologue first: it only needs the expert id, not Stage1's rows.
        b_prologue()
        rocdl.sched_barrier(0)
        post_ready = ready_fn()
        rocdl.sched_barrier(0)
        emit_a_scales()
        for kt in range_constexpr(A_AHEAD):
            emit_a(kt)
        if const_expr(post_ready is not None):
            post_ready()
    TAIL_KT = max(0, K_TILES - 3)
    for kt in range_constexpr(K_TILES):
        s = kt % b_stages
        # A(0..min(K, kt+A_AHEAD)-1) are issued; all but the groups after
        # A(kt) must be done. The slot refilled below was read in step
        # kt-1, whose MFMAs already consumed those reads; the barrier
        # orders them (every wave) before the refill and publishes A(kt).
        rocdl.wait_asyncmark(min(K_TILES - 1, kt + A_AHEAD - 1) - kt)
        rocdl.s_barrier()
        rocdl.sched_barrier(0)
        # A fragments first: their LDS latency overlaps the VMEM issue below.
        sa = read_a_scales(kt)
        read_a(kt)
        rocdl.sched_barrier(0)
        emit_a(kt + A_AHEAD)
        # Keep the A DMA ahead of this step's B loads: vmcnt retires in issue
        # order, and LLVM put the DMA last, so waiting for A(kt) also waited for
        # B(kt+1) and the 4th B stage bought no lookahead.
        rocdl.sched_barrier(0)
        emit_b(kt + b_stages - 1)
        if const_expr(tail_fn is not None and kt == TAIL_KT):
            tail_fn()
        rocdl.sched_barrier(0)
        sbs = kt % BS_ST
        sbw = [Vec(st_bs[sbs][mni].load())[0] for mni in range_constexpr(nPairs)]
        if const_expr(bs_odd):
            sbw = [fx.Int32(v).shrui(bs_shift) for v in sbw]
        rocdl.s_setprio(1)
        if const_expr(A_LOOK > 0):
            # A-fragment-major: fragment g + A_LOOK is read before group g's
            # MFMAs (sched_barrier keeps LLVM from hoisting every read up front).
            for g in range_constexpr(len(a_groups)):
                i, k = a_groups[g]
                if const_expr(g + A_LOOK < len(a_groups)):
                    read_a_frag(kt, *a_groups[g + A_LOOK])
                    rocdl.sched_barrier(0)
                for J in range_constexpr(numAccN):
                    fx.gemm(
                        mma_atoms[(2 * k + i % 2, 2 * k + J % 2)],
                        c_frags[i][J],
                        a_frags[i][k],
                        st_bq[(kt * kHalves + k) % HR][J] if HR > 0 else st_bq[s][J][k],
                        c_frags[i][J],
                        scale_a=sa[i // 2],
                        scale_b=sbw[J // 2],
                    )
                if const_expr(HR > 0 and i == kMChunks - 1):
                    # Half k's MFMAs are issued: its slot takes half + HR.
                    # sched_barrier pins the refill between the MFMAs that read
                    # the slot and the next half's (LLVM would hoist it).
                    rocdl.sched_barrier(0)
                    issue_bh(kt * kHalves + k + HR)
                    rocdl.sched_barrier(0)
        order = (
            []
            if A_LOOK > 0
            else [(J, sub) for J in range(numAccN) for sub in range(kScaleSubBlocks)]
        )
        for oi in range_constexpr(len(order)):
            J, sub = order[oi]
            mma_one_j(
                J,
                J % 2,
                sa[sub],
                sbw[J // 2],
                st_bq[s],
                a_frags,
                c_frags,
                mma_atoms,
                i0=2 * sub,
                single_rg=BM == 16,
                k_halves=kHalves,
            )
        rocdl.s_setprio(0)
        rocdl.sched_barrier(0)
    # The epilogue reuses the A ring as its accumulator slab.
    fx.rocdl.s_waitcnt(vmcnt=0, lgkmcnt=0)
    if const_expr(done_fn is not None):
        rocdl.sched_barrier(0)
        done_fn()
    rocdl.s_barrier()
    accm_vecs = [
        [c_frags[i][J].load() for J in range(numAccN)] for i in range(kMChunks)
    ]
    return accm_vecs, m_row, n_block_idx, N_OUT_rt
