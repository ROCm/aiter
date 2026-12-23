# SPDX-License-Identifier: MIT
"""GEMM bodies of MegaMoEInternode.

* GMM1 (``_gemm1_body``, run inside stage1): gate/up + activation + MXFP4 quant
  of h1, one m-block of ``32 * tile_group`` rows per job, BN = 256.
* GMM2 runs in stage2 kernel1 as ``gemm2_pipe.gemm2_compute_pipe``; this
  module keeps the MFMA/scale helpers it shares (``mma_one_j``, ``scale_view``,
  ``scale_mma_atoms``).
"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels.gemm_common_gfx1250 import (
    batched_situv2,
    fclamp_f32,
    fmin_f32,
    situv2_consts,
)

from .. import buffer_ops
from ..act import swiglu_mul_batch
from ..kernels_common import LOG2E

# Re-exported for gemm2_pipe.
from ..mega_moe.gemm2 import mma_one_j, scale_mma_atoms, scale_view  # noqa: F401
from ..mxfp4_gemm_common import (
    _buffer_rsrc,
    _fabs_f32,
    _global_i32_buffer_tiles,
    _inline_dpp_quad_amax,
    _layout_idx,
    _lds_ptr3,
    _lds_swizzle_mask,
    _raw,
    bq_bytes_for,
    k_half_for,
    k_tiles_total_for,
    kas_per_chunk_dw_for,
    kbs_c_n1_for,
    kBS_stride_k0_dw,
    kmchunks_for,
    kStages,
    lds_acc_bytes_for,
    lds_swizzle_mask_f8,
    num_n_blocks_for,
)
from .common import _e8m0_from_amax
from .communication import load_i32_published
from .mega_moe_internode_config import (
    GEMM1_B_CM_DEFAULT,
    GEMM1_B_CMS,
    GEMM1_B_PF_DEFAULT,
    GEMM1_B_PFS,
)


def _silu_mul_batch(gs, us):
    e = [fx.Float32(rocdl.exp2(T.f32, _raw(g * fx.Float32(-LOG2E)))) for g in gs]
    sig = [fx.Float32(rocdl.rcp(T.f32, _raw(fx.Float32(1.0) + ei))) for ei in e]
    return [gs[i] * sig[i] * us[i] for i in range(len(gs))]


def _gate_up_batch(
    gs,
    us,
    *,
    act="silu",
    swiglu_limit=None,
    situ_beta=4.0,
    situ_linear_beta=25.0,
):
    """Compile-time activation epilogue for the fused A4W4 port.

    Keep the original SiLU implementation as the default fast path so existing
    code objects remain bitwise stable.  SiTUv2 reuses the batched
    transcendental helpers of AITER's generic mixed-MoE kernel.  ``swigluoai``
    (AITER's ActivationType.Swiglu) clamps the gate above and the up value to
    +-swiglu_limit, then computes g * sigmoid(1.702 * g) * (u + 1), as
    MegaMoEV2 does.  The host accepts ``silu``, ``situv2`` and ``swigluoai``.
    """

    if act == "silu" and swiglu_limit is None:
        return _silu_mul_batch(gs, us)
    if act == "silu":
        # SiLU with DSV4 clamping: gate <= L and -L <= up <= L, then exp2 + rcp.
        # batched_silu_swiglu uses v_tanh, available only on gfx1250; gfx950 compilation fails.
        limit = float(swiglu_limit)
        if math.isinf(limit):
            return _silu_mul_batch(gs, us)
        hi, lo = fx.Float32(limit), fx.Float32(-limit)
        return _silu_mul_batch(
            [fmin_f32(g, hi) for g in gs], [fclamp_f32(u, lo, hi) for u in us]
        )

    if act == "situv2":
        consts = situv2_consts(
            fx.Float32(float(situ_beta)),
            fx.Float32(float(situ_linear_beta)),
        )
        return batched_situv2(
            list(zip(gs, us)), consts=consts, range_constexpr=range_constexpr
        )
    if act == "swigluoai":
        # SwiGLU-OAI (GPT-OSS style): gate <= L and -L <= up <= L, then
        # gate * sigmoid(1.702 * gate) * (up + 1).
        return swiglu_mul_batch(gs, us, fx.Float32(-float(swiglu_limit)))
    raise ValueError(f"unsupported A4W4 GMM1 activation {act!r}")


def _gemm1_vmcnt_after_a(kt_next, k_tiles, a_pf, b_pf, a_vmem, b_vmem):
    """vmem instructions one wave issued after A(kt_next) by the end of K step
    kt_next - 1, which GMM1's step-end wait leaves in flight. The prologue
    issues A(k) (k < a_pf) and B(k) (k < b_pf) in k order; step s issues
    A(s + a_pf), then B(s + b_pf). A takes a_vmem instructions, B b_vmem."""
    order = []
    for k in range(max(a_pf, b_pf)):
        if k < a_pf:
            order.append(("A", k))
        order.append(("B", k))
    for s in range(kt_next):
        order += [("A", s + a_pf), ("B", s + b_pf)]
    order = [(kind, k) for kind, k in order if k < k_tiles]
    after = order[order.index(("A", kt_next)) + 1 :]
    n = sum(a_vmem if kind == "A" else b_vmem for kind, _ in after)
    assert n < 64, f"GMM1 vmcnt {n} exceeds the 6-bit counter"
    return n


class _BRefillSpread:
    """b_spread: one K step's B refill pieces; piece i issues before MFMA unit
    i * units // len(pieces) of the step, so all issue by the last unit."""

    def __init__(self, pieces, units):
        self.pieces = pieces
        self.at = [i * units // len(pieces) for i in range(len(pieces))]

    def tick(self, unit):
        for piece, at in zip(self.pieces, self.at):
            if at == unit:
                piece()


@flyc.jit
def _gemm1_body_m16(
    lds_raw_ptr,
    arg_aq,
    arg_ascale,
    arg_bq,
    arg_bscale,
    arg_eids,
    arg_mind,
    arg_aqout,
    arg_ascaleout,
    bx_i32,
    lane,
    wave,
    i32_ntok,
    *,
    BM,
    BN,
    BK,
    K,
    N_OUT,
    NE,
    act="silu",
    swiglu_limit=None,
    situ_beta=4.0,
    situ_linear_beta=25.0,
    aqin_row_base=False,
    aqout_row_base=False,
    a_dtype="fp4",
    b_pf=GEMM1_B_PF_DEFAULT,
    b_spread=False,
    b_cm=GEMM1_B_CM_DEFAULT,
    lane_remat=False,
    a_row_bytes=None,
    as_row_dw=None,
    expert=None,
    b_dtype="fp4",
    a_group_ahead=False,
    as_clamp_rows=False,
    mind_fn=None,
    row_tile=None,
):
    # mind_fn(idx): the input row of m-block row idx (stage1 _sort_group_rows)
    # instead of arg_mind[idx].
    # row_tile: the m-block's first 32-row tile when it is not m_block * BM / 32
    # (stage1's 64-row body on a 96-row group: arg_eids stays indexed by group).
    # B (weight) stream, all compile time; the defaults are the original stream.
    # b_pf: K steps a B tile (and its scales) is loaded ahead into registers.
    # The A LDS DMA keeps its distance of kStages steps (three LDS slots).
    # b_spread: a step's B refill goes into fresh registers and is issued
    # spread over the step's MFMAs (the intranode ring GEMM's load gap)
    # instead of after the last MFMA that reads the slot it overwrites.
    # b_cm: cache modifier of the B loads (2 = NT, 0 = cached, 3 = SC0|NT).
    # b_dtype "fp8" (shared experts' MXFP8 W1, shuffle_weight(16, 16) bytes):
    # each 16x16x128 MFMA takes 8 B dwords per lane instead of 4, loaded as
    # two 16-byte reads, K bytes [16g, +16) and [64 + 16g, +16) of lane group g
    # as the FP8 A fragment (512 bytes per 32 K bytes of 16 columns);
    # B scales are the same 1x32 E8M0 words. "fp4" keeps the routed body.
    # Shared experts (shared_experts.py) read A straight from the input rail
    # records: ``arg_mind`` None maps m-block row r to A row r (no tile map),
    # ``a_row_bytes`` / ``as_row_dw`` are the record stride in bytes / dwords
    # for A and its packed 1x32 scales, and ``expert`` (wave-uniform i32)
    # replaces the per-m-block expert id load. Defaults keep the routed body.
    # as_clamp_rows: A-scale rows >= i32_ntok read row 0 instead (the A
    # payload is already bounded by its buffer descriptor), so A may be a
    # caller's unpadded [ntok, K] buffer; those rows' outputs are discarded.
    # lane_remat (stage1 PAD_SKIP, BM32 body next to a BM96 body): rebuild
    #   the epilogue's lane from v_mbcnt as BM96/128 do. Otherwise its
    #   tx-derived row/scale offsets are hoisted out of the persistent job
    #   loop, spilled at the kernel's 256 VGPRs, and each scratch reload's
    #   vmcnt(0) waits for the h1 store before it (2 per BM32 job).
    # h1 and its scales are stored write-through (SC0|SC1, as Stage2's
    # push) so a GPU-local reader on another XCD sees them once the wave's
    # vmcnt retires, without an L2 write-back (single fused kernel: GEMM2
    # starts on a tile group as soon as its GMM1 jobs are counted).
    # aqout_row_base: the h1 output exceeds the i32 byte range (mtpr > 4096), so
    # the m-block's row offset goes into the 64-bit base and the store index only
    # covers the BM rows of this block. Off: the original single-base addressing.
    # aqin_row_base: compact EP32 inputs can exceed signed-i32 byte offsets.
    # Use 64-bit global addresses for those loads; smaller inputs retain the
    # direct buffer-to-LDS DMA path and its existing instruction sequence.
    is_f8_a = a_dtype == "fp8"
    assert b_dtype in ("fp4", "fp8"), b_dtype
    is_f8_b = b_dtype == "fp8"
    B_FMT = 0 if is_f8_b else 4  # MFMA cbsz/blgp format code of B
    KH_TILE = BK if is_f8_a else BK // 2
    K_HALF = k_half_for(K)
    KB_ROW = K if is_f8_b else K_HALF  # W1 bytes per output column
    A_ROW_BYTES = (
        (K if is_f8_a else K_HALF) if a_row_bytes is None else int(a_row_bytes)
    )
    K_TILES_TOTAL = k_tiles_total_for(K, BK)
    kAS_per_chunk_dw = kas_per_chunk_dw_for(K)
    # B scales pad their K groups to eight like A scales (shuffle_scale_a16w4 /
    # e8m0_shuffle); mxfp4_gemm_common's kbs_* truncate instead.
    kBS_stride_n0_dw = kAS_per_chunk_dw
    kBS_per_expert_dw = kbs_c_n1_for(N_OUT) * kBS_stride_n0_dw
    BQ_BYTES = NE * N_OUT * KB_ROW if is_f8_b else bq_bytes_for(NE, N_OUT, K)
    BSCALE_BYTES = NE * kBS_per_expert_dw * 4
    NUM_N_BLOCKS = num_n_blocks_for(N_OUT, BN)
    inter = N_OUT // 2
    OUT_AS_PER_CHUNK_DW = kas_per_chunk_dw_for(inter)
    K_G2_HALF = inter if is_f8_a else k_half_for(inter)
    kAStages, kSubBlocks, kMChunks, _ = _bm_constants(BM, BN, KH_TILE, K_TILES_TOTAL)

    BN_INT = BN // 2
    assert b_pf in GEMM1_B_PFS, f"GMM1 B prefetch must be one of {GEMM1_B_PFS}"
    assert b_cm in GEMM1_B_CMS, f"GMM1 B cache modifier must be one of {GEMM1_B_CMS}"
    b_aux = b_cm
    # Four 16-column N subtiles per wave: two each for gate and up.
    NJ = BN // 64
    assert BN == 256, f"GMM1 BN must be 256, got {BN}"
    assert BM in (16, 32, 64, 96, 128), f"unsupported GMM1 BM: {BM}"
    assert BM != 16 or is_f8_a
    assert BM != 96 or is_f8_a, "GMM1 BM96 requires FP8 activation"
    # 8 waves per CTA (PR6881 layout, two waves per SIMD at <= 256 registers):
    # each wave takes all BM rows of a 32-column slice (16 gate + 16 up), so the
    # CTA reads B once; the B-scale word holds an n0 pair and the odd wave shifts
    # its bytes down so the MFMA byte select stays compile-time.
    NW = 8
    NJW = NJ // 2  # 16-column B tiles per wave
    # A LDS DMA: 8-row calls, so at most BM // 8 waves share it (BM 32 x 8
    # waves: waves 0-3 only; the others' vmcnt waits just get looser).
    DMA_ROWS = 4 if is_f8_a else 8
    A_NW = min(NW, BM // DMA_ROWS)
    A_ROWS_W = BM // A_NW  # rows a DMA wave moves into LDS each K step
    kDmaW = A_ROWS_W // DMA_ROWS
    wave_a = (
        wave % fx.Int32(A_NW) if A_NW < NW else wave
    )  # in-range row index for every wave

    n_block_idx = bx_i32 % fx.Int32(NUM_N_BLOCKS)
    m_block_idx = bx_i32 // fx.Int32(NUM_N_BLOCKS)
    if const_expr(row_tile is None):
        m_row = m_block_idx * fx.Int32(max(BM, 32))
    else:
        m_row = row_tile * fx.Int32(32)
    if const_expr(expert is None):
        # Peers publish tile_expert(_group), tile_row_input and the A scales while this
        # CU may hold their lines from an earlier job: read them with sc0 | sc1.
        e = rocdl.readfirstlane(T.i32, _raw(load_i32_published(arg_eids, m_block_idx)))
    else:
        e = expert

    def _mind_at(idx):
        if const_expr(mind_fn is not None):
            return mind_fn(idx)
        if const_expr(arg_mind is None):
            return idx
        return load_i32_published(arg_mind, idx)

    # h1 is written at the physical tile the m-block reads from.
    m_row_out = m_row

    lane_div_16 = lane // fx.Int32(16)
    lane_mod_16 = lane % fx.Int32(16)
    lane_div_8 = lane // fx.Int32(8)
    lane_mod_8 = lane % fx.Int32(8)

    aq_num_records = fx.Int64(i32_ntok) * fx.Int64(A_ROW_BYTES)

    # fx.copy's BufferCopy/BufferCopyLDS atoms take soffset as an element count,
    # not the bytes buffer_ops.buffer_load's soffset_bytes expects.
    bq_tiles = _global_i32_buffer_tiles(arg_bq, BQ_BYTES, 4)
    bq_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(b_aux), fx.Int32)
    bq_reg_lay = fx.make_layout(4, 1)

    bscale_tiles = _global_i32_buffer_tiles(arg_bscale, BSCALE_BYTES, 1)
    bscale_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
    bscale_reg_lay = fx.make_layout(1, 1)

    # LDS alias scopes: A's LDS DMA contributes to vmcnt. Without alias.scope,
    # LLVM conservatively waits for all outstanding LDS DMA before LDS accesses.
    # This inserts vmcnt(0) before each A ds_read,
    # defeating the two-step A prefetch. Give each A slot and the A-scale region
    # a separate scope on both reads and writes, so LLVM waits only for that slot's DMA.
    from flydsl._mlir import ir as _ir

    N_SCOPES = kAStages + 1
    _dom = '#llvm.alias_scope_domain<id = distinct[0]<>, description = "gmm1_lds">'
    _sc = _ir.ArrayAttr(
        _ir.Attribute.parse(
            "["
            + ", ".join(
                f"#llvm.alias_scope<id = distinct[{i + 1}]<>, domain = {_dom}>"
                for i in range(N_SCOPES)
            )
            + "]"
        )
    )
    _scopes = [_sc[i] for i in range(N_SCOPES)]  # [A slots, A-scale]

    def _scope_attrs(idx):
        return {
            "alias_scopes": _ir.ArrayAttr.get([_scopes[idx]]),
            "noalias_scopes": _ir.ArrayAttr.get(
                [_scopes[j] for j in range(N_SCOPES) if j != idx]
            ),
        }

    _lds_base_i32 = fx.Int32(fx.ptrtoint(lds_raw_ptr))
    _asc_base_i32 = _lds_base_i32 + fx.Int32(kAStages * BM * KH_TILE)
    # arg_aq is wave-uniform, but the fused kernel derives it from a loaded
    # region address, so LLVM keeps it in VGPRs and wraps every A LDS DMA in a
    # readfirstlane waterfall loop (42 per job and wave). Make it an SGPR value.
    aq_rsrc = _buffer_rsrc(
        fx.Int64(rocdl.readfirstlane(T.i64, fx.Int64(arg_aq).ir_value())),
        aq_num_records,
    )

    # Union LDS region [s_aq | s_asc], reused as lds_acc (f32 accumulator) in
    # the epilogue. s_aq/lds_acc start at lds_raw_ptr; s_asc follows at
    # +kAStages*BM*KH_TILE.

    cached_actual_row = []
    for sub in range_constexpr(kDmaW):
        a_lane_row = lane_div_16 if is_f8_a else lane_div_8
        idx = (
            m_row + wave_a * fx.Int32(A_ROWS_W) + fx.Int32(sub * DMA_ROWS) + a_lane_row
        )
        cached_actual_row.append(_mind_at(idx))

    # -- b_load_s_base[j] (HIP 412-416), readfirstlane'd uniform per wave ------
    N0_HALF = N_OUT // 32
    b_load_s_base = []
    for j in range_constexpr(NJW):
        tile_il = n_block_idx * fx.Int32(BN // 16) + wave * fx.Int32(NJW) + fx.Int32(j)
        g = tile_il & fx.Int32(1)
        n0 = tile_il >> fx.Int32(1)
        col = (g * fx.Int32(N0_HALF) + n0) * fx.Int32(16)
        v = (e * fx.Int32(N_OUT) + col) * fx.Int32(KB_ROW)
        b_load_s_base.append(rocdl.readfirstlane(T.i32, v))

    # -- b_scale_s_base / _hi (HIP 418-429) -----------------------------------
    # One B-scale word covers two adjacent 16-column n0 blocks, exactly this wave's pair.
    np_gate = n_block_idx * fx.Int32(BN // 64) + wave // fx.Int32(2)
    bs_shift = (wave % fx.Int32(2)) * fx.Int32(8)
    np_list = [np_gate, np_gate + fx.Int32(N_OUT // 64)]
    b_scale_s_base, b_scale_s_base_hi = [], []
    for mw in range_constexpr(2):
        base = (
            e * fx.Int32(kBS_per_expert_dw) + np_list[mw] * fx.Int32(kBS_stride_n0_dw)
        ) * fx.Int32(4)
        base = rocdl.readfirstlane(T.i32, base)
        b_scale_s_base.append(base)
        b_scale_s_base_hi.append(base + fx.Int32(16 * kBS_stride_k0_dw * 4))

    accm = [[None] * NJW for _ in range(kMChunks)]
    b = [[[None, None] for _ in range(NJW)] for _ in range(b_pf)]
    b_scale_v = [[None, None] for _ in range(b_pf)]

    def issue_a_load_lds(slot, kt):
        if const_expr(A_NW < NW):
            if wave < fx.Int32(A_NW):
                _issue_a_load_lds(slot, kt)
        else:
            _issue_a_load_lds(slot, kt)

    def _issue_a_load_lds(slot, kt):
        rows = cached_actual_row
        for sub in range_constexpr(kDmaW):
            lds_row = wave * fx.Int32(A_ROWS_W) + fx.Int32(sub * DMA_ROWS)
            if const_expr(is_f8_a):
                mask = lds_swizzle_mask_f8(lds_row + lane_div_16, KH_TILE)
                lane_col = lane_mod_16 * fx.Int32(16)
            else:
                mask = _lds_swizzle_mask(lds_row + lane_div_8)
                lane_col = lane_mod_8 * fx.Int32(16)
            off = fx.Int32(slot * (BM * KH_TILE)) + lds_row * fx.Int32(KH_TILE)
            if const_expr(aqin_row_base):
                actual_row = rows[sub]
                valid_row = (actual_row >= fx.Int32(0)) & (actual_row < i32_ntok)
                safe_row = valid_row.select(actual_row, fx.Int32(0))
                address = (
                    fx.Int64(arg_aq)
                    + fx.Int64(safe_row) * fx.Int64(A_ROW_BYTES)
                    + fx.Int64(lane_col ^ mask)
                    + fx.Int64(kt * KH_TILE)
                )
                pointer_type = fx.PointerType.get(
                    fx.Int32.ir_type, fx.AddressSpace.Global, 16
                )
                values = fx.Vector(
                    fx.ptr_load(
                        fx.inttoptr(pointer_type, address),
                        result_type=fx.Vector.make_type(4, fx.Int32),
                    )
                )
                values = valid_row.select(values, fx.Vector.filled(4, 0, fx.Int32))
                destination = fx.add_offset(
                    fx.recast_iter(fx.Int32, lds_raw_ptr),
                    (off + lane * fx.Int32(16)) // fx.Int32(4),
                )
                fx.ptr_store(values, destination)
            else:
                voffset = (lane_col ^ mask) + rows[sub] * fx.Int32(A_ROW_BYTES)
                # A wave-uniform LDS base, with 16B per lane.
                rocdl.raw_ptr_buffer_load_lds(
                    aq_rsrc,
                    _lds_ptr3(_lds_base_i32, off),
                    fx.Int32(16),
                    voffset,
                    fx.Int32(kt * KH_TILE),
                    fx.Int32(0),
                    fx.Int32(0),
                    **_scope_attrs(slot),
                )

    def issue_a_ds_read(slot, first_m=0, count_m=kMChunks, first_half=0, count_half=2):
        mask = (
            lds_swizzle_mask_f8(lane_mod_16, KH_TILE)
            if is_f8_a
            else _lds_swizzle_mask(lane_mod_16)
        )
        a = [[None, None] for _ in range(kMChunks)]
        for k in range_constexpr(first_half, first_half + count_half):
            col0 = lane_div_16 * fx.Int32(16) + fx.Int32(k * (128 if is_f8_a else 64))
            lds_col = col0 ^ mask
            # Constant block offsets fold into ds_read immediates. Keeping the
            # lane address separate avoids hoisting one VGPR per row and slot.
            lane_ptr = fx.add_offset(
                fx.recast_iter(fx.Uint8, lds_raw_ptr),
                lane_mod_16 * fx.Int32(KH_TILE) + lds_col,
            )
            for i in range_constexpr(first_m, first_m + count_m):
                block_off = (slot * BM + i * 16) * KH_TILE
                lo = Vec(
                    llvm.LoadOp(
                        Vec.make_type(4, fx.Int32),
                        fx.to_llvm_ptr(fx.add_offset(lane_ptr, block_off)),
                        alignment=16,
                        **_scope_attrs(slot),
                    ).result
                )
                if const_expr(is_f8_a):
                    hi_ptr = fx.add_offset(
                        fx.recast_iter(fx.Uint8, lds_raw_ptr),
                        lane_mod_16 * fx.Int32(KH_TILE)
                        + ((col0 + fx.Int32(64)) ^ mask),
                    )
                    hi = Vec(
                        llvm.LoadOp(
                            Vec.make_type(4, fx.Int32),
                            fx.to_llvm_ptr(fx.add_offset(hi_ptr, block_off)),
                            alignment=16,
                            **_scope_attrs(slot),
                        ).result
                    )
                    a[i][k] = Vec.from_elements(
                        [lo[j] for j in range_constexpr(4)]
                        + [hi[j] for j in range_constexpr(4)],
                        fx.Int32,
                    )
                else:
                    a[i][k] = lo
        return a

    def issue_a_scale_ds_read(kt):
        out = []
        for sub in range_constexpr(kSubBlocks):
            # Keep constant terms (sub, kt) outside *4 so they fold into ds_read immediates.
            # Otherwise each (kt, sub) address needs a VGPR and spills at the 8-wave limit of 256.
            # Each scratch reload also inserts vmcnt(0), draining the B prefetch pipeline.
            lds_b = (lane_div_16 * fx.Int32(16) + lane_mod_16) * fx.Int32(4) + fx.Int32(
                (sub * kAS_per_chunk_dw + kt * 64) * 4
            )
            out.append(
                llvm.LoadOp(
                    T.i32,
                    _lds_ptr3(_asc_base_i32, lds_b),
                    alignment=4,
                    **_scope_attrs(kAStages),
                ).result
            )
        return out

    # ascale_gather: A-scale is stored in source-token row-major order, K/32 bytes
    # per row, written contiguously once per (token, dest) by Stage1. Use arg_mind
    # to fetch 8 bytes from each of two rows (n_lane, n_lane+16) and form the DMA
    # path's BM32 LDS layout:
    #   dword(ku, k_lane, n_lane) = [A[8ku+k], B[8ku+k], A[8ku+4+k], B[8ku+4+k]]
    # Byte order is ikxdl*2 + im_a, matching Stage1 fanout's scatter formula.
    # Issue the global load at the start of the prologue and write LDS afterward.
    # The final _wait_lds_barrier(lgkmcnt(0)+barrier) orders writes before reads.
    _GS_ITEMS = kSubBlocks * 16 * K_TILES_TOTAL
    _GS_THREADS = NW * 64
    _GS_PASS = (_GS_ITEMS + _GS_THREADS - 1) // _GS_THREADS
    _GS_ROW_DW = K // 32 // 4 if as_row_dw is None else int(as_row_dw)

    def gather_a_scale_issue():
        tid = wave * fx.Int32(64) + lane
        loads = []
        for p in range_constexpr(_GS_PASS):
            w = tid + fx.Int32(p * _GS_THREADS)
            w = (w < fx.Int32(_GS_ITEMS)).select(w, fx.Int32(0))
            sub = w // fx.Int32(16 * K_TILES_TOTAL)
            rem = w % fx.Int32(16 * K_TILES_TOTAL)
            n_lane = rem % fx.Int32(16)
            ku = rem // fx.Int32(16)
            row0 = m_row + sub * fx.Int32(32) + n_lane
            ra = _mind_at(row0)
            rb = ra if BM == 16 else _mind_at(row0 + fx.Int32(16))
            if const_expr(as_clamp_rows):
                ra = (ra < i32_ntok).select(ra, fx.Int32(0))
                rb = (rb < i32_ntok).select(rb, fx.Int32(0))
            da = ra * fx.Int32(_GS_ROW_DW) + ku * fx.Int32(2)
            db = rb * fx.Int32(_GS_ROW_DW) + ku * fx.Int32(2)
            # Carry one LDS byte base through the prologue; k*16 dwords is immediate.
            # This saves two VGPRs per iteration.
            sub = (
                sub * fx.Int32(kAS_per_chunk_dw) + ku * fx.Int32(64) + n_lane
            ) * fx.Int32(4)
            loads.append(
                (
                    sub,
                    n_lane,
                    ku,
                    load_i32_published(arg_ascale, da),
                    load_i32_published(arg_ascale, da + fx.Int32(1)),
                    load_i32_published(arg_ascale, db),
                    load_i32_published(arg_ascale, db + fx.Int32(1)),
                )
            )
        return loads

    def gather_a_scale_write(loads):
        m8 = fx.Int32(0xFF)
        # Out-of-range work items clamp to item 0 and write the same value without a branch.
        for sub, n_lane, ku, a_lo, a_hi, b_lo, b_hi in loads:
            for k in range_constexpr(4):
                sh = fx.Int32(8 * k)
                v = (
                    ((a_lo >> sh) & m8)
                    | (((b_lo >> sh) & m8) << fx.Int32(8))
                    | (((a_hi >> sh) & m8) << fx.Int32(16))
                    | (((b_hi >> sh) & m8) << fx.Int32(24))
                )
                lds_b = sub + fx.Int32(k * 64)
                llvm.StoreOp(
                    _raw(v),
                    _lds_ptr3(_asc_base_i32, lds_b),
                    alignment=4,
                    **_scope_attrs(kAStages),
                )

    def issue_b_load_j(b_slot, K_C, j):
        if const_expr(is_f8_b):
            # Half (one MFMA, 128 K bytes) = 2048 bytes of the 16 columns, in
            # 32-byte K-blocks of 512 bytes (two 16-row x 16-byte halves). As
            # the FP8 A fragment, lane group g takes K bytes [16g, 16g + 16)
            # and [64 + 16g, 64 + 16g + 16): K-block g // 2, half g % 2, and
            # the same 1024 bytes (two K-blocks) further.
            v = (
                ((lane_div_16 // fx.Int32(2)) * fx.Int32(512))
                + ((lane_div_16 % fx.Int32(2)) * fx.Int32(256))
                + (lane_mod_16 * fx.Int32(16))
                + fx.Int32(K_C * 4096)
            )
            for half in range_constexpr(2):
                parts = []
                for h in range_constexpr(2):
                    tile_idx = (v + fx.Int32(half * 2048 + h * 1024)) // fx.Int32(16)
                    r = fx.make_rmem_tensor(bq_reg_lay, fx.Int32)
                    fx.copy(
                        bq_copy_atom,
                        fx.slice(bq_tiles, (None, tile_idx)),
                        r,
                        soffset=b_load_s_base[j] // fx.Int32(4),
                    )
                    parts.append(fx.Vector(r.load()))
                b_slot[j][half] = fx.Vector.from_elements(
                    [parts[0][i] for i in range_constexpr(4)]
                    + [parts[1][i] for i in range_constexpr(4)],
                    fx.Int32,
                )
            return
        v = (
            (lane_div_16 * fx.Int32(256))
            + (lane_mod_16 * fx.Int32(16))
            + fx.Int32(K_C * 2048)
        )
        for half in range_constexpr(2):
            tile_idx = (v + fx.Int32(half * 1024)) // fx.Int32(16)
            r = fx.make_rmem_tensor(bq_reg_lay, fx.Int32)
            fx.copy(
                bq_copy_atom,
                fx.slice(bq_tiles, (None, tile_idx)),
                r,
                soffset=b_load_s_base[j] // fx.Int32(4),
            )
            b_slot[j][half] = r.load()

    def issue_b_scale_load(bs_slot, K_C):
        v = ((lane_div_16 * fx.Int32(16)) + lane_mod_16) * fx.Int32(4)
        K_C_HI = K_C // 16
        imm = (K_C - K_C_HI * 16) * (kBS_stride_k0_dw * 4)
        for mw in range_constexpr(2):
            s_off = b_scale_s_base[mw] if K_C_HI == 0 else b_scale_s_base_hi[mw]
            idx = (v + fx.Int32(imm)) // fx.Int32(4)
            r = fx.make_rmem_tensor(bscale_reg_lay, fx.Int32)
            fx.copy(
                bscale_copy_atom,
                fx.slice(bscale_tiles, (None, idx)),
                r,
                soffset=s_off // fx.Int32(4),
            )
            bs_slot[mw] = r.load()[0]

    def _bs_use(bs_slot):
        # Odd waves move bytes 1/3 to 0/2 (in_b is always 0). Shifting at the
        # consuming K step, not at load, keeps the compiler from draining the B
        # prefetch with vmcnt(0) right after the step barrier.
        return [fx.Int32(bs_slot[mw]) >> bs_shift for mw in range_constexpr(2)]

    mfma_ty = T.f32x4
    zero4 = fx.Vector.filled(4, 0.0, fx.Float32)

    def mfma_cluster(
        b_slot, a, a_scale, bs_slot, J, init, first_sub=0, count_sub=kSubBlocks
    ):
        mni = J % 2
        in_b = J // 2
        sb = bs_slot[mni]
        bJ0, bJ1 = b_slot[J][0], b_slot[J][1]
        for sub in range_constexpr(first_sub, first_sub + count_sub):
            i0 = sub * 2 + 0
            i1 = sub * 2 + 1
            sa = a_scale[sub]
            if const_expr(init):
                accm[i0][J] = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                    mfma_ty,
                    [
                        a[i0][0],
                        bJ0,
                        zero4,
                        0 if is_f8_a else 4,
                        B_FMT,
                        0,
                        sa,
                        0 + in_b,
                        sb,
                    ],
                )
                accm[i1][J] = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                    mfma_ty,
                    [
                        a[i1][0],
                        bJ0,
                        zero4,
                        0 if is_f8_a else 4,
                        B_FMT,
                        1,
                        sa,
                        0 + in_b,
                        sb,
                    ],
                )
            else:
                accm[i0][J] = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                    mfma_ty,
                    [
                        a[i0][0],
                        bJ0,
                        accm[i0][J],
                        0 if is_f8_a else 4,
                        B_FMT,
                        0,
                        sa,
                        0 + in_b,
                        sb,
                    ],
                )
                accm[i1][J] = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                    mfma_ty,
                    [
                        a[i1][0],
                        bJ0,
                        accm[i1][J],
                        0 if is_f8_a else 4,
                        B_FMT,
                        1,
                        sa,
                        0 + in_b,
                        sb,
                    ],
                )
            accm[i0][J] = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                mfma_ty,
                [
                    a[i0][1],
                    bJ1,
                    accm[i0][J],
                    0 if is_f8_a else 4,
                    B_FMT,
                    2,
                    sa,
                    2 + in_b,
                    sb,
                ],
            )
            accm[i1][J] = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                mfma_ty,
                [
                    a[i1][1],
                    bJ1,
                    accm[i1][J],
                    0 if is_f8_a else 4,
                    B_FMT,
                    3,
                    sa,
                    2 + in_b,
                    sb,
                ],
            )

    def mfma_row(b_slot, a, a_scale, bs_slot, J, i, init):
        in_b = J // 2
        sb = bs_slot[J % 2]
        sa = a_scale[i // 2]
        previous = zero4 if init else accm[i][J]
        accm[i][J] = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
            mfma_ty, [a[i][0], b_slot[J][0], previous, 0, B_FMT, i % 2, sa, in_b, sb]
        )
        accm[i][J] = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
            mfma_ty,
            [a[i][1], b_slot[J][1], accm[i][J], 0, B_FMT, 2 + i % 2, sa, 2 + in_b, sb],
        )

    # B vmem instructions per K step: NJW j x 2 halves of dwordx4 (x2 for fp8),
    # plus 2 B-scale loads.
    _B_VMEM_PER_STEP = NJW * 2 * (2 if is_f8_b else 1) + 2

    # Use a bare s_barrier here. gpu.barrier() lowers to an LDS
    # workgroup release fence, s_barrier, and acquire fence. SIMemoryLegalizer emits
    # S_WAITCNT_lds_direct for the release fence; SIInsertWaitcnts turns this into
    # a wait for all outstanding LDS DMA, ignoring alias scopes. Merging it with
    # the explicit s_waitcnt tightens vmcnt(24) to vmcnt(10), forcing A(kt+2) to
    # finish one step early (28 ISA sites become vmcnt(10) lgkmcnt(0)). Explicit
    # vmcnt(N)+lgkmcnt(0) already provides cross-wave visibility; no extra fence is needed.

    def _wait_lds_barrier(vmcnt):
        # As in mega_moe/gemm_util.wait_lds_barrier: lgkmcnt(0) completes this wave's
        # ds_read, and vmcnt(N) completes the A DMA issued at this step's start.
        # The N later B prefetch instructions remain in flight; then synchronize waves.
        fx.rocdl.s_waitcnt(vmcnt=vmcnt, lgkmcnt=0)
        rocdl.s_barrier()

    # Follow MegaMoEv2 do_tile: wait_lds_barrier at each step's end, three A stages,
    # and DMA two steps ahead. At step kt, load A(kt+2) into slot (kt+2)%3, which
    # all waves finished reading at the previous step's lgkmcnt(0)+barrier.
    # At step kt's end, wait only for A(kt+1); the later B(kt+1), A(kt+2), and
    # B(kt+2) remain in flight. Each wave loads one quarter of the rows via LDS DMA
    # but reads all rows, so both completion and cross-wave synchronization are required.
    _A_DMA_PER_STEP = kDmaW

    def _vmcnt_after_a(kt_next):
        # vmem issued after A(kt_next): B(kt_next), plus A(kt_next+1) and B(kt_next+1)
        # if present at the default B distance; b_pf moves the B loads (see the helper).
        return _gemm1_vmcnt_after_a(
            kt_next, K_TILES_TOTAL, kStages, b_pf, _A_DMA_PER_STEP, _B_VMEM_PER_STEP
        )

    # b_spread: the MFMA units a step's refill is spread over (one mfma_row on
    # the A8 BM96/128 schedules, one mfma_cluster otherwise).
    _B_SPREAD_UNITS = kMChunks * NJW if is_f8_a and BM in (96, 128) else NJW

    gs_loads = gather_a_scale_issue()
    for K_C in range_constexpr(max(kStages, b_pf)):
        if const_expr(K_C < K_TILES_TOTAL):
            rocdl.sched_barrier(0)
            if const_expr(kStages > K_C):
                issue_a_load_lds(K_C % 3, K_C)
                rocdl.sched_barrier(0)
            for j in range_constexpr(NJW):
                issue_b_load_j(b[K_C], K_C, j)
            issue_b_scale_load(b_scale_v[K_C], K_C)
            rocdl.sched_barrier(0)
    gather_a_scale_write(gs_loads)
    _wait_lds_barrier(_vmcnt_after_a(0))
    for kt in range_constexpr(K_TILES_TOTAL):
        has_next = kt + 1 < K_TILES_TOTAL
        a_refill = kt + kStages < K_TILES_TOTAL
        refill = kt + b_pf < K_TILES_TOTAL
        slot_b = kt % b_pf
        spread = None
        if const_expr(b_spread and refill):
            b_next = [[None, None] for _ in range(NJW)]
            bs_next = [None, None]
            spread = _BRefillSpread(
                [
                    functools.partial(issue_b_load_j, b_next, kt + b_pf, J)
                    for J in range(NJW)
                ]
                + [functools.partial(issue_b_scale_load, bs_next, kt + b_pf)],
                _B_SPREAD_UNITS,
            )
        if const_expr(a_refill):
            rocdl.sched_barrier(0)
            issue_a_load_lds((kt + kStages) % 3, kt + kStages)
            rocdl.sched_barrier(0)
        bs_cur = _bs_use(b_scale_v[slot_b])
        if const_expr(a_group_ahead):
            asc_cur = issue_a_scale_ds_read(kt)
            operand = issue_a_ds_read(kt % 3, 0, 1, 0, 1)[0][0]
            for group in range_constexpr(kMChunks * 2):
                row, half = divmod(group, 2)
                if const_expr(group + 1 < kMChunks * 2):
                    next_row, next_half = divmod(group + 1, 2)
                    rocdl.sched_barrier(0)
                    following = issue_a_ds_read(kt % 3, next_row, 1, next_half, 1)[
                        next_row
                    ][next_half]
                    rocdl.sched_barrier(0)
                for column in range_constexpr(NJW):
                    previous = zero4 if kt == 0 and half == 0 else accm[row][column]
                    accm[row][column] = rocdl.mfma_scale_f32_16x16x128_f8f6f4(
                        mfma_ty,
                        [
                            operand,
                            b[slot_b][column][half],
                            previous,
                            0,
                            B_FMT,
                            2 * half + row % 2,
                            asc_cur[row // 2],
                            2 * half + column // 2,
                            bs_cur[column % 2],
                        ],
                    )
                    rocdl.sched_barrier(0)
                    if const_expr(refill and group + 1 == kMChunks * 2):
                        issue_b_load_j(b[slot_b], kt + b_pf, column)
                if const_expr(group + 1 < kMChunks * 2):
                    operand = following
        elif const_expr(is_f8_a and BM == 96):
            asc_cur = issue_a_scale_ds_read(kt)
            # Keep the first four M16 slices streamed as in production.
            for first_m in range_constexpr(kMChunks - 2):
                rocdl.sched_barrier(0)
                a_cur = issue_a_ds_read(kt % 3, first_m, 1)
                for J in range_constexpr(NJW):
                    if const_expr(spread is not None):
                        spread.tick(first_m * NJW + J)
                    mfma_row(
                        b[slot_b],
                        a_cur,
                        asc_cur,
                        bs_cur,
                        J,
                        first_m,
                        init=(kt == 0),
                    )
                    rocdl.sched_barrier(0)
            # Keep only the last two M16 A fragments live across J0/J1.
            # J0 can then refill B without duplicating A LDS reads. Existing
            # scheduling barriers enforce the measured producer/consumer order;
            # no stable high-level copy operation expresses that compiler fence.
            a_tail = issue_a_ds_read(kt % 3, kMChunks - 2, 2)
            for J in range_constexpr(NJW):
                for first_m in range_constexpr(kMChunks - 2, kMChunks):
                    if const_expr(spread is not None):
                        spread.tick(
                            (kMChunks - 2) * NJW + 2 * J + first_m - (kMChunks - 2)
                        )
                    mfma_row(
                        b[slot_b],
                        a_tail,
                        asc_cur,
                        bs_cur,
                        J,
                        first_m,
                        init=(kt == 0),
                    )
                    rocdl.sched_barrier(0)
                if const_expr(refill and spread is None):
                    issue_b_load_j(b[slot_b], kt + b_pf, J)
                rocdl.sched_barrier(0)
        elif const_expr(is_f8_a and BM == 128):
            asc_cur = issue_a_scale_ds_read(kt)
            # Retain every B operand until both M halves consume it. No A
            # fragment survives across halves; B prefetch happens only once.
            for first_m in range_constexpr(kMChunks):
                rocdl.sched_barrier(0)
                a_cur = issue_a_ds_read(kt % 3, first_m, 1)
                for J in range_constexpr(NJW):
                    if const_expr(spread is not None):
                        spread.tick(first_m * NJW + J)
                    mfma_row(
                        b[slot_b],
                        a_cur,
                        asc_cur,
                        bs_cur,
                        J,
                        first_m,
                        init=(kt == 0),
                    )
                    rocdl.sched_barrier(0)
                    if const_expr(
                        refill and spread is None and first_m + 1 == kMChunks
                    ):
                        issue_b_load_j(b[slot_b], kt + b_pf, J)
                    rocdl.sched_barrier(0)
        else:
            if const_expr(BM == 128):
                asc_cur = issue_a_scale_ds_read(kt)
                a_cur = issue_a_ds_read(kt % 3)
            else:
                a_cur = issue_a_ds_read(kt % 3)
                asc_cur = issue_a_scale_ds_read(kt)
            for J in range_constexpr(NJW):
                if const_expr(spread is not None):
                    spread.tick(J)
                if const_expr(BM != 128):
                    rocdl.sched_barrier(0)
                    rocdl.s_setprio(1)
                if const_expr(BM == 16):
                    mfma_row(b[slot_b], a_cur, asc_cur, bs_cur, J, 0, init=(kt == 0))
                else:
                    mfma_cluster(b[slot_b], a_cur, asc_cur, bs_cur, J, init=(kt == 0))
                if const_expr(BM != 128):
                    rocdl.s_setprio(0)
                rocdl.sched_barrier(0)
                if const_expr(refill and spread is None):
                    issue_b_load_j(b[slot_b], kt + b_pf, J)
                rocdl.sched_barrier(0)
        if const_expr(spread is not None):
            # The slot's last reader has issued; the refill becomes the slot.
            b[slot_b] = b_next
            b_scale_v[slot_b] = bs_next
        elif const_expr(refill):
            issue_b_scale_load(b_scale_v[slot_b], kt + b_pf)
        if const_expr(has_next):
            _wait_lds_barrier(_vmcnt_after_a(kt + 1))

    gpu.barrier()

    if const_expr(is_f8_a and (BM in (96, 128) or lane_remat)):
        # Reconstruct physical wave lanes after the MFMA chain. The explicit
        # hardware count avoids keeping epilogue lane coordinates live across
        # GEMM. Counting an all-ones mask returns lane0..63 independently of
        # the current execution mask; this does not change the output mapping.
        # Inline asm with side effects, not rocdl.mbcnt_lo/hi: those are pure,
        # so LLVM CSEs them with the kernel-entry lane and hoists the result
        # out of the persistent job loop again (the spill this avoids).
        epi_lane = fx.Int32(
            llvm.inline_asm(
                T.i32,
                [],
                "v_mbcnt_lo_u32_b32 $0, -1, 0\n\tv_mbcnt_hi_u32_b32 $0, -1, $0",
                "=v",
                has_side_effects=True,
            )
        )
        lane_div_16 = epi_lane // fx.Int32(16)
        lane_mod_16 = epi_lane % fx.Int32(16)

    # lds_acc reuses the s_aq region (offset 0) as an f32 accumulator.
    # A BN+4 row stride without column XOR removes epilogue LDS bank conflicts.
    # _bm_constants already sizes LDS for BN+4.
    _epi_swz_selfcheck(BM, BN)
    ACC_STRIDE = BN + _EPI_ACC_PAD
    acc_layout = fx.make_layout((BM, BN), (ACC_STRIDE, 1))

    def acc_idx(row, col):
        return _layout_idx(acc_layout, row, col)

    acc_copy_atom = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
    acc_reg_lay = fx.make_layout(1, 1)
    acc_flat_view = fx.make_view(
        fx.recast_iter(fx.Float32, lds_raw_ptr),
        fx.make_layout(BM * ACC_STRIDE, 1),
    )
    acc_flat_tiles = fx.logical_divide(acc_flat_view, fx.make_layout(1, 1))

    def acc_store(idx, value):
        r = fx.make_rmem_tensor(acc_reg_lay, fx.Float32)
        r.store(fx.Vector.from_elements([fx.Float32(value)], fx.Float32))
        fx.copy(acc_copy_atom, r, fx.slice(acc_flat_tiles, (None, idx)))

    def acc_load(idx):
        r = fx.make_rmem_tensor(acc_reg_lay, fx.Float32)
        fx.copy(acc_copy_atom, fx.slice(acc_flat_tiles, (None, idx)), r)
        return r.load()[0]

    def store_acc_rows(i_first, i_count):
        # M16 chunks [i_first, i_first + i_count) into the LDS accumulator (rows relative to i_first).
        for i in range_constexpr(i_first, i_first + i_count):
            row_base = fx.Int32((i - i_first) * 16) + lane_div_16 * fx.Int32(4)
            for J in range_constexpr(NJW):
                is_up = (J % 2) == 1
                J_local = J // 2
                col_local = (
                    wave * fx.Int32(NJW // 2 * 16)
                    + fx.Int32(J_local * 16)
                    + lane_mod_16
                )
                lds_col = (fx.Int32(BN // 2) + col_local) if is_up else col_local
                vec = fx.Vector(accm[i][J])
                for v in range_constexpr(4):
                    idx = acc_idx(row_base + fx.Int32(v), lds_col)
                    acc_store(idx, vec[v])

    store_acc_rows(0, kMChunks)
    gpu.barrier()

    if const_expr(is_f8_a and (BM in (96, 128) or lane_remat)):
        quant_lane = fx.Int32(
            llvm.inline_asm(
                T.i32,
                [],
                "v_mbcnt_lo_u32_b32 $0, -1, 0\n\tv_mbcnt_hi_u32_b32 $0, -1, $0",
                "=v",
                has_side_effects=True,
            )
        )
        # Same side-effecting v_mbcnt as epi_lane above (not hoistable).
        tx_i32 = wave * fx.Int32(64) + quant_lane
    else:
        tx_i32 = fx.Int32(gpu.thread_id("x"))
    # 16 threads per row; the second 256 threads (half = 1) take the next
    # 32-row block in the same pass.
    m_lane = (tx_i32 % fx.Int32(256)) // fx.Int32(16)
    n_lane = tx_i32 % fx.Int32(16)
    wave_grp = n_lane // fx.Int32(4)
    kk = n_lane % fx.Int32(4)

    aqout_layout = fx.make_layout((BM, K_G2_HALF), (K_G2_HALF, 1))
    # UniversalCopy has no nontemporal/cache-hint knob; dropped (perf-neutral).
    if const_expr(aqout_row_base):
        aqout_row0 = fx.Int32(0)
        aqout_base = fx.Int64(arg_aqout) + fx.Int64(m_row_out) * fx.Int64(K_G2_HALF)
    else:
        aqout_row0 = m_row_out
        aqout_base = fx.Int64(arg_aqout)
    _H1_CM = 17  # SC0 | SC1 (no NT)
    aqout_rsrc = buffer_ops.create_buffer_resource_from_addr(aqout_base)
    ascaleout_rsrc = buffer_ops.create_buffer_resource_from_addr(
        fx.Int64(arg_ascaleout)
    )

    def _epi_row(row_local):
        """SwiGLU + FP4 quant of this thread's 8 columns of one h1 row; returns its e8m0."""
        gate_vs = [None] * 8
        up_vs = [None] * 8
        for ee in range_constexpr(8):
            col_in_grp = fx.Int32(8) * kk + fx.Int32(ee)
            gate_col = wave_grp * fx.Int32(32) + col_in_grp
            up_col = fx.Int32(128) + gate_col
            gate_vs[ee] = acc_load(acc_idx(row_local, gate_col))
            up_vs[ee] = acc_load(acc_idx(row_local, up_col))
        result = _gate_up_batch(
            gate_vs,
            up_vs,
            act=act,
            swiglu_limit=swiglu_limit,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
        )
        if const_expr(is_f8_a):
            # The established A8W4 path materializes activation in BF16
            # before MXFP8 requantization; retain that rounding boundary.
            result = [value.to(fx.BFloat16).to(fx.Float32) for value in result]

        local_max = _fabs_f32(result[0])
        for ee in range_constexpr(1, 8):
            local_max = local_max.maximumf(_fabs_f32(result[ee]))
        lm_i = _inline_dpp_quad_amax(fx.Int32(_raw(local_max).bitcast(T.i32)))
        local_max = fx.Float32(_raw(lm_i).bitcast(T.f32))

        e8m0, qscale = _e8m0_from_amax(local_max, max_norm=448.0 if is_f8_a else 6.0)
        qscale_raw = _raw(qscale)
        words = []
        if const_expr(is_f8_a):
            for word in range_constexpr(2):
                packed = fx.full(2, 0, fx.Int16)
                for pair in range_constexpr(2):
                    idx = word * 4 + pair * 2
                    packed = rocdl.cvt_scalef32_pk_fp8_f32(
                        Vec.make_type(2, fx.Int16),
                        packed,
                        _raw(result[idx]),
                        _raw(result[idx + 1]),
                        qscale_raw,
                        pair,
                    )
                words.append(Vec(packed).bitcast(fx.Int32)[0])
            byte_pos = (
                n_block_idx * fx.Int32(BN_INT)
                + wave_grp * fx.Int32(32)
                + kk * fx.Int32(8)
            )
        else:
            packed_i32 = _raw(fx.Int32(0))
            for w in range_constexpr(4):
                packed_i32 = rocdl.cvt_scalef32_pk_fp4_f32(
                    T.i32,
                    packed_i32,
                    _raw(result[2 * w]),
                    _raw(result[2 * w + 1]),
                    qscale_raw,
                    w,
                )
            words.append(fx.Int32(packed_i32))
            byte_pos = (
                n_block_idx * fx.Int32(BN_INT // 2)
                + wave_grp * fx.Int32(16)
                + kk * fx.Int32(4)
            )
        out_row = aqout_row0 + row_local
        store_off = _layout_idx(aqout_layout, out_row, byte_pos)
        for word in range_constexpr(2 if is_f8_a else 1):
            buffer_ops.buffer_store(
                words[word],
                aqout_rsrc,
                store_off + fx.Int32(word * 4),
                cache_modifier=_H1_CM,
                offset_is_bytes=True,
            )
        return e8m0

    # (chunk, ku, wave_grp, m_lane) -> dword index; shape is a placeholder.
    ascaleout_layout = fx.make_layout(
        (1 << 20, 2, 4, 16), (OUT_AS_PER_CHUNK_DW, 64, 16, 1)
    )
    ku_o = n_block_idx >> fx.Int32(1)
    ikxdl = n_block_idx & fx.Int32(1)

    def _store_scale_pair(sub, s_lo, s_hi):
        # rows sub*32 + m_lane and sub*32 + 16 + m_lane share one i16.
        if const_expr(row_tile is None):
            chunk = m_block_idx * fx.Int32(kSubBlocks) + sub
        else:
            chunk = row_tile + sub
        dword_off = _layout_idx(ascaleout_layout, chunk, ku_o, wave_grp, m_lane)
        pair_i32 = s_lo | (s_hi << fx.Int32(8))
        addr = dword_off * fx.Int32(4) + ikxdl * fx.Int32(2)
        buffer_ops.buffer_store(
            pair_i32.to(fx.Int16),
            ascaleout_rsrc,
            addr,
            cache_modifier=_H1_CM,
            offset_is_bytes=True,
        )

    if const_expr(kSubBlocks == 1):
        # BM 32 x 8 waves: one 32-row block; the first 256 threads take it.
        if tx_i32 < fx.Int32(256):
            s_lo = _epi_row(m_lane)
            s_hi = fx.Int32(0) if BM == 16 else _epi_row(fx.Int32(16) + m_lane)
            if kk == fx.Int32(0):
                _store_scale_pair(fx.Int32(0), s_lo, s_hi)
    else:
        epi_half = tx_i32 // fx.Int32(256)
        for ps in range_constexpr(kSubBlocks // 2):
            sub = fx.Int32(ps * 2) + epi_half
            s_lo = _epi_row(sub * fx.Int32(32) + m_lane)
            s_hi = _epi_row(sub * fx.Int32(32) + fx.Int32(16) + m_lane)
            if kk == fx.Int32(0):
                _store_scale_pair(sub, s_lo, s_hi)

        if const_expr(kSubBlocks % 2):  # noqa: SIM102
            # An odd final BM32 sub-block belongs to the first four waves.
            # No CTA barrier occurs inside _epi_row or _store_scale_pair.
            if tx_i32 < fx.Int32(256):
                sub = fx.Int32(kSubBlocks - 1)
                s_lo = _epi_row(sub * fx.Int32(32) + m_lane)
                s_hi = _epi_row(sub * fx.Int32(32) + fx.Int32(16) + m_lane)
                if kk == fx.Int32(0):
                    _store_scale_pair(sub, s_lo, s_hi)


# Preserve the private import spelling used by the fused wrappers while making
# the JIT function name itself layout-versioned.  FlyDSL keys its persistent
# cache by JIT function, not only by the emitted GPU symbol.
_gemm1_body = _gemm1_body_m16


# Bank-conflict-free LDS layout for the f32 epilogue accumulator (BN=256 only).
# The old (BM,BN):(BN,1) layout writes one f32 per lane across 16 columns x 4 rows.
# Four rows hit the same bank, causing four-way conflicts with 64 banks.
# ds_read_b128 has two-way conflicts in CDNA4's four documented phases:
# 16 lanes per phase (T0-3,T12-15,T20-23,T24-27, etc.), two m rows and two wave_grp.
# The new layout uses a BN+4 dword row stride without column XOR. Adjacent
# rows shift by four banks (one 16B block). Write row 4k shifts by 16k banks,
# so 64 lanes cover all 64 banks. Each read phase's two rows occupy even/odd
# 16B blocks, covering 64 banks; CDNA3's eight phases on 32 banks are also conflict-free.
# XOR by wave_grp would reintroduce two-way read conflicts under these phase
# groups, as verified by the self-check model. Logical values remain bitwise
# identical, and addresses remain lane base + compile-time constant. Extra
# LDS is BM*4*4 bytes (2KB for BM=128).
_EPI_ACC_PAD = 4

# ds_read_b128 lane phases from nod-ai amdgpu_kernel_optimization_guide.md measurements.
_B128_PHASES_CDNA4 = (
    (0, 1, 2, 3, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25, 26, 27),
    (32, 33, 34, 35, 44, 45, 46, 47, 52, 53, 54, 55, 56, 57, 58, 59),
    (4, 5, 6, 7, 8, 9, 10, 11, 16, 17, 18, 19, 28, 29, 30, 31),
    (36, 37, 38, 39, 40, 41, 42, 43, 48, 49, 50, 51, 60, 61, 62, 63),
)
_B128_PHASES_CDNA3 = tuple(
    tuple(b + a + i for i in range(4)) + tuple(b + c + i for i in range(4))
    for b in (0, 32)
    for a, c in ((0, 20), (4, 16), (8, 28), (12, 24))
)


_EPI_SWZ_CHECKED = set()


def _epi_swz_selfcheck(BM, BN):
    """Check the _gemm1_body epilogue addresses using compile-time Python integers.
    With a BN+4 stride, b128 reads are 16B-aligned. Writes (b32, one phase of 64
    lanes or two phases of 32 lanes) and reads (four CDNA4 phases or eight CDNA3
    phases) have no bank conflicts.
    """
    key = (BM, BN)
    if key in _EPI_SWZ_CHECKED:
        return
    stride = BN + _EPI_ACC_PAD
    assert BN == 256 and BM % 16 == 0, (BM, BN)
    assert (stride * 4) % 16 == 0

    def _ways(addrs, width, banks, groups):
        worst = 1
        for g in groups:
            cnt = {}
            for l in g:
                for d in range(width):
                    a = addrs[l] + d
                    cnt.setdefault(a % banks, set()).add(a)
            worst = max(worst, max(len(v) for v in cnt.values()))
        return worst

    for wave in range(4):
        for J in range(BN // 64):
            up = BN // 2 if J % 2 == 1 else 0
            for v in range(4):
                addrs = [
                    ((lane // 16) * 4 + v) * stride
                    + wave * (BN // 8)
                    + (J // 2) * 16
                    + lane % 16
                    + up
                    for lane in range(64)
                ]
                assert _ways(addrs, 1, 64, (range(64),)) == 1, "epi store conflict 64"
                assert (
                    _ways(addrs, 1, 32, (range(32), range(32, 64))) == 1
                ), "epi store conflict 32"
        for up in (0, 128):
            for h in (0, 1):
                addrs = []
                for lane in range(64):
                    tx = wave * 64 + lane
                    m, n = tx // 16, tx % 16
                    wg, kk = n // 4, n % 4
                    a = m * stride + up + wg * 32 + kk * 8 + 4 * h
                    assert a % 4 == 0
                    addrs.append(a)
                assert (
                    _ways(addrs, 4, 64, _B128_PHASES_CDNA4) == 1
                ), "epi load conflict cdna4"
                assert (
                    _ways(addrs, 4, 32, _B128_PHASES_CDNA3) == 1
                ), "epi load conflict cdna3"
    _EPI_SWZ_CHECKED.add(key)


def _bm_constants(BM, BN, KH_TILE, K_TILES_TOTAL):
    # The production pipeline uses three A stages with DMA two steps ahead.
    # LDS does not grow: three A stages plus scales use BM*496B, below BM*BN*4 reuse space.
    kAStages = 3
    kSubBlocks = (BM + 31) // 32
    kMChunks = kmchunks_for(BM)
    s_aq_bytes = kAStages * BM * KH_TILE
    s_asc_bytes = kSubBlocks * K_TILES_TOTAL * 256
    lds_acc_bytes = lds_acc_bytes_for(BM, BN + _EPI_ACC_PAD)
    lds_bytes = max(s_aq_bytes + s_asc_bytes, lds_acc_bytes)
    return kAStages, kSubBlocks, kMChunks, lds_bytes
