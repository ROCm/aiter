# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Gluon (gfx950) sparse decode for DeepSeek-V4 and MLA (GLM-5).

One kernel serves two geometries, selected by the ROPE_SEPARATE constexpr:

    False:        rope gets no LDS buffer of its own, either because it
        lives inside the pow-2 row (DSv4) or because there is none at all
        (GLM-5.3-Flash, ROPE_DIM=0). One LDS buffer, kv_smem
        [BLOCK_K, HEAD_SIZE], one QK MFMA chain, V = that same buffer.
    True (MLA):   rope is appended (kv_lora_rank latent + rope = QK width;
        V = the latent only). A second pow-2 LDS buffer, rope_smem, holds the
        K-only rope and the QK contraction chains a second MFMA into the first.
        The KV buffer is the entire V in both geometries.

Cache formats (Fmt.KIND), per segment. vLLM calls both packed kinds
--kv-cache-dtype fp8_ds_mla, one name for two byte layouts told apart by model
generation, so the tags here carry the generation instead:

    "bf16"            full-row bf16
    "fp8_scalar"      whole-row fp8 + a single per-tensor f32 scale (k_scale).
                      The scale never touches the tile loop: K-side folds into
                      qk_scale, V-side into p.
    "fp8_g64"         whole-row fp8 + separate f32 per-64 kv_scales
    "fp8_dsv4_mla"    DeepSeek-V4, 584 B per token: 448 fp8 | 64 bf16 rope
                      (576 B data rows) + an 8 B UE8M0-per-64 trailer after the
                      block's rows (7 scales + 1 B pad). Rope lives inside the
                      512-wide head dim, so V is the whole row.
    "fp8_dsv32_mla"   DeepSeek-V3.2 (also Kimi-K3), 656 B per token, token-major
                      records: 512 fp8 | 4 f32 per-128 scales | 64 bf16 rope.
                      Rope is appended, so this requires ROPE_SEPARATE.

Tile walks, per segment (_segment):

    _dsv4_segment     fp8_dsv4_mla: slot ids a tile ahead, 16 lanes x 32 B per row,
                      softmax row reductions through LDS (_row_reduce_lds)
    _async_segment    ASYNC_LDS: the tile copied straight into LDS (fp8 dots)
    _staged_segment   the other formats: gathered into registers, dequantized,
                      stored to LDS; fp8 tiles are gathered a tile ahead

Output: the attention kernel without SPLIT_K, else _sparse_mla_reduce. Either store
can apply the inverse RoPE + MXFP8 epilogue (_epilogue_store).
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.core import PropagateNan
from triton.language.core import _aggregate as aggregate
from triton.language.target_info import is_hip_cdna3, is_hip_cdna4

from aiter.ops.triton._triton_kernels.common.pid_preprocessing import remap_xcd
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr
from aiter.ops.triton.utils.common_utils import strip_annotate

# Triton's default max ignores NaN, which on AMD costs a canonicalize per
# operand. Nothing here produces NaN (masked lanes are -inf and the all-masked
# row is guarded), so propagate instead.
_MAX_PROP_NAN: gl.constexpr = gl.constexpr(PropagateNan.ALL)

# Lazy softmax (DSV4, 64 heads): rescale only when a row max grows by more
# than 2^LAZY_T over the stale reference; past 2^LAZY_OVF redo the tile exactly.
LAZY_T: gl.constexpr = gl.constexpr(16.0)
LAZY_OVF: gl.constexpr = gl.constexpr(64.0)

_CG: gl.constexpr = gl.constexpr(".cg")
_NO_CACHE: gl.constexpr = gl.constexpr("")


@gluon.jit
def _max2(a, b):
    return gl.maximum(a, b, propagate_nan=_MAX_PROP_NAN)


@gluon.jit
def _rmax(x, axis):
    return gl.reduce(x, axis, _max2)


@gluon.constexpr_function
def _row_partials_layout(lin, n_warps):
    """Layout that reads per-warp row partials back from LDS."""
    reg = [[0, 1 << i] for i in range(n_warps.bit_length() - 1)]
    reg += [[b[0], 0] for b in lin.reg_bases if b[0] != 0]
    lane = [[b[0], 0] for b in lin.lane_bases]
    warp = [[b[0], 0] for b in lin.warp_bases]
    return gl.DistributedLinearLayout(
        reg_bases=reg,
        lane_bases=lane,
        warp_bases=warp,
        block_bases=[],
        shape=[lin.shape[0], n_warps],
    )


@gluon.constexpr_function
def _row_partials_repl_layout(lin, n_warps):
    """[BM, NW] per-warp row partials replicated into every warp: each warp
    holds all of them (zero warp bases), so a reduce over both dims stays
    in-warp and yields a program-uniform scalar. 64 rows over the 64 lanes."""
    bm = lin.shape[0]
    reg = [[0, 1 << i] for i in range(n_warps.bit_length() - 1)]
    lane = [[1 << i, 0] for i in range(6)]
    reg += [[1 << i, 0] for i in range(6, bm.bit_length() - 1)]
    warp = [[0, 0] for _ in lin.warp_bases]
    return gl.DistributedLinearLayout(
        reg_bases=reg,
        lane_bases=lane,
        warp_bases=warp,
        block_bases=[],
        shape=[bm, n_warps],
    )


@gluon.jit
def _row_partials(cfg, x, IS_MAX: gl.constexpr):
    """Per-key-warp row max / sum of an MFMA-layout [BM, BK] tile (in-warp)."""
    NW: gl.constexpr = cfg.N_WARPS
    BM: gl.constexpr = cfg.BLOCK_M
    BK: gl.constexpr = cfg.BLOCK_K
    # The 16-key MFMA columns are dealt to the key warps in turn: key = (rep, warp, 16).
    REP: gl.constexpr = BK // (16 * NW)
    gl.static_assert(BK == 16 * NW * REP, "16-key MFMA columns per key warp")
    lin: gl.constexpr = gl.to_linear_layout(cfg.qk_layout, [BM, BK])
    if REP == 1:
        x3 = gl.reshape(gl.convert_layout(x, lin), [BM, NW, BK // NW])
        if IS_MAX:
            part = _rmax(x3, 2)
        else:
            part = gl.sum(x3, axis=2)
    else:
        x4 = gl.reshape(gl.convert_layout(x, lin), [BM, REP, NW, 16])
        if IS_MAX:
            part = _rmax(_rmax(x4, 3), 1)
        else:
            part = gl.sum(gl.sum(x4, axis=3), axis=1)
    return part


@gluon.jit
def _row_partials_finish(cfg, red_smem, IS_MAX: gl.constexpr):
    """Read the per-warp partials stored by _row_partials back and reduce them."""
    NW: gl.constexpr = cfg.N_WARPS
    lin: gl.constexpr = gl.to_linear_layout(
        cfg.qk_layout, [cfg.BLOCK_M, cfg.BLOCK_K]
    )
    LD: gl.constexpr = _row_partials_layout(lin, NW)
    allp = red_smem.load(LD)
    if IS_MAX:
        r = _rmax(allp, 1)
    else:
        r = gl.sum(allp, axis=1)
    return gl.convert_layout(r, gl.SliceLayout(1, cfg.qk_layout))


@gluon.jit
def _row_reduce_lds(cfg, x, red_smem, IS_MAX: gl.constexpr):
    """Row max or sum across the key warps through red_smem: one barrier,
    and gl.reduce's summation order."""
    red_smem.store(_row_partials(cfg, x, IS_MAX))
    return _row_partials_finish(cfg, red_smem, IS_MAX)


@gluon.jit
def _softmax_pv_shared(
    cfg,
    S,
    m_i,
    l_i,
    acc,
    qk_scale,
    kv_smem,
    red_max,
    red_sum,
    p_smem,
    excl=None,
    L2D: gl.constexpr = False,
):
    """Exact online-softmax step + PV where the row-sum partials and P share
    one LDS barrier (separate buffers, so the max read does not fence them).
    excl (lazy overflow redo): elements already in acc against m_i; they count
    in l_new but are left out of this step's MFMA operand.
    L2D: l_i is a per-element [BM, BK] partial row sum in qk_layout (reduced
    across lanes and warps once per segment), so no row-sum exchange here."""
    neg_inf = float("-inf")
    red_max.store(_row_partials(cfg, S, True))
    m_block = _row_partials_finish(cfg, red_max, True) * qk_scale
    m_new = _max2(m_i, m_block)
    m_new = gl.where(m_new > neg_inf, m_new, 0.0)
    p = gl.exp2(S * qk_scale - m_new[:, None])
    alpha = gl.exp2(m_i - m_new)
    if not L2D:
        red_sum.store(_row_partials(cfg, p, False))
    if excl is not None:
        p_smem.store(gl.where(excl, 0.0, p).to(gl.bfloat16))
    else:
        p_smem.store(p.to(gl.bfloat16))
    if L2D:
        l_new = l_i * alpha[:, None] + p
    else:
        l_new = l_i * alpha + _row_partials_finish(cfg, red_sum, False)
    p_dot = p_smem.load(cfg.p_layout)
    v = kv_smem.load(cfg.v_layout)
    alpha_pv = gl.convert_layout(alpha, gl.SliceLayout(1, cfg.pv_layout))
    acc = acc * alpha_pv[:, None]
    acc = gl.amd.cdna4.mfma(p_dot, v, acc)
    return m_new, l_new, acc


@gluon.jit
def _softmax_pv_lazy(
    cfg,
    S,
    m_i,
    l_i,
    acc,
    qk_scale,
    kv_smem,
    red_max,
    red_sum,
    p_smem,
    L2D: gl.constexpr = False,
):
    """Lazy step against the stale max m_i: P, its row sums and the per-warp
    row max excess all go through one barrier, and acc is left unscaled unless
    some row's max grew past 2^LAZY_T; past 2^LAZY_OVF the tile is redone
    exactly."""
    BM: gl.constexpr = cfg.BLOCK_M
    x = S * qk_scale - m_i[:, None]
    # Per-element overflow mask (NaN and +inf fail it): the hot MFMA adds only
    # the elements that are safe against m_i, so it does not wait on the
    # CTA-wide dmax reduction; an overflowing tile adds the rest below.
    ok = x <= LAZY_OVF
    p = gl.where(ok, gl.exp2(x), 0.0)
    red_max.store(_row_partials(cfg, x, True))
    if not L2D:
        red_sum.store(_row_partials(cfg, p, False))
    p_smem.store(p.to(gl.bfloat16))
    lin: gl.constexpr = gl.to_linear_layout(cfg.qk_layout, [BM, cfg.BLOCK_K])
    REPL: gl.constexpr = _row_partials_repl_layout(lin, cfg.N_WARPS)
    p_dot = p_smem.load(cfg.p_layout)
    v = kv_smem.load(cfg.v_layout)
    acc = gl.amd.cdna4.mfma(p_dot, v, acc)
    dall = red_max.load(REPL)
    # NaN (m_i = -inf with masked scores) and +inf fail this test.
    dmax = _rmax(_rmax(dall, 1), 0)
    ovf = not (dmax <= LAZY_OVF)
    m_new = m_i
    if L2D:
        l_new = l_i + p
    else:
        l_new = l_i + _row_partials_finish(cfg, red_sum, False)
    if dmax > LAZY_T:
        if dmax <= LAZY_OVF:
            # Rebase after the MFMA: P was valid against m_i.
            d = gl.maximum(_row_partials_finish(cfg, red_max, True), 0.0)
            alpha = gl.exp2(-d)
            m_new = m_i + d
            if L2D:
                l_new = l_new * alpha[:, None]
            else:
                l_new = l_new * alpha
            alpha_pv = gl.convert_layout(alpha, gl.SliceLayout(1, cfg.pv_layout))
            acc = acc * alpha_pv[:, None]
    if ovf:
        # acc holds the ok elements against m_i; the exact step rescales it to
        # the new max and adds only the excluded elements.
        m_new, l_new, acc = _softmax_pv_shared(
            cfg, S, m_i, l_i, acc, qk_scale, kv_smem, red_max, red_sum, p_smem, ok,
            L2D,
        )
    return m_new, l_new, acc


@gluon.jit
def _cache_load(
    ptr,
    row,
    col,
    USE_BUFFER_LOAD: gl.constexpr,
    mask=None,
    other=None,
    CACHE: gl.constexpr = _CG,
):
    """Gather rows[i] + col[j]. row is the per-token offset in ptr's element
    units; col a small compile-time arange. Keeping them apart resolves one
    pointer per token on the 64-bit path (the column offset folds into the
    load's immediate) instead of a 64-bit add per element."""
    if USE_BUFFER_LOAD:
        return gl.amd.cdna4.buffer_load(
            ptr=ptr,
            offsets=row.to(gl.int32)[:, None] + col.to(gl.int32)[None, :],
            mask=mask,
            other=other,
            cache=CACHE,
        )
    row_ptr = ptr + row.to(gl.int64)
    return gl.load(
        row_ptr[:, None] + col[None, :],
        mask=mask,
        other=other,
        cache_modifier=CACHE,
    )


@gluon.jit
def _fp8_to_f32(x_u8, FP8_TY: gl.constexpr):
    return x_u8.to(FP8_TY, bitcast=True).to(gl.float32)


@gluon.jit
def _fp8_to_bf16(x_u8, FP8_TY: gl.constexpr):
    # Exact: fp8's 3 mantissa bits fit bf16's 8.
    return x_u8.to(FP8_TY, bitcast=True).to(gl.bfloat16)


@gluon.jit
def _scale_load(
    ptr,
    row,
    valid,
    USE_BUFFER_LOAD: gl.constexpr,
    gather_l: gl.constexpr,
    scl_l: gl.constexpr,
    NG: gl.constexpr,
    W_FULL: gl.constexpr,
    MASKED: gl.constexpr,
    OTHER: gl.constexpr,
    CACHE: gl.constexpr = _CG,
    RAW: gl.constexpr = False,
):
    """Gather the NG per-group scales of each token and broadcast to W_FULL
    columns. Indexing the full row with offs // GROUP would build a
    [BLOCK_K, W_FULL] pointer tensor for NG distinct values, and only
    buffer_load's 32-bit offsets CSE that redundancy away. scl_l is chosen so
    the broadcast lands on gather_l as a register rename (assert_trivial
    proves it).
    Element type follows ptr: u8 E8M0 bytes (OTHER=127 -> 2^0) or f32
    (OTHER=0.0 -> masked lanes dequant to 0). RAW returns the [BLOCK_K, NG]
    scales unbroadcast."""
    cols = gl.arange(0, NG, layout=gl.SliceLayout(0, scl_l))
    rows = gl.convert_layout(row, gl.SliceLayout(1, scl_l))
    if MASKED:
        m = gl.convert_layout(valid, gl.SliceLayout(1, scl_l))[:, None]
        if USE_BUFFER_LOAD:
            sc = gl.amd.cdna4.buffer_load(
                ptr=ptr,
                offsets=rows.to(gl.int32)[:, None] + cols[None, :],
                mask=m,
                other=OTHER,
                cache=CACHE,
            )
        else:
            sc = gl.load(
                (ptr + rows.to(gl.int64))[:, None] + cols[None, :],
                mask=m,
                other=OTHER,
                cache_modifier=CACHE,
            )
    else:
        if USE_BUFFER_LOAD:
            sc = gl.amd.cdna4.buffer_load(
                ptr=ptr,
                offsets=rows.to(gl.int32)[:, None] + cols[None, :],
                cache=CACHE,
            )
        else:
            sc = gl.load(
                (ptr + rows.to(gl.int64))[:, None] + cols[None, :],
                cache_modifier=CACHE,
            )
    if not RAW:
        sc = _widen_scales(sc, gather_l, NG, W_FULL)
    return sc


@gluon.jit
def _widen_scales(sc, gather_l: gl.constexpr, NG: gl.constexpr, W_FULL: gl.constexpr):
    """Broadcast [BLOCK_K, NG] group scales to [BLOCK_K, W_FULL] in gather_l
    (a register rename)."""
    wide = gl.expand_dims(sc, 2).broadcast_to([sc.shape[0], NG, W_FULL // NG])
    return gl.convert_layout(
        wide.reshape([sc.shape[0], W_FULL]), gather_l, assert_trivial=True
    )


@gluon.jit
def _split2(x):
    """Register split along dim 1: [A, B] -> two [A, B//2] in the input's own
    layout. Free only while the column direction is a per-lane register repeat;
    assert_trivial turns anything else into a compile error."""
    layout: gl.constexpr = x.type.layout
    x_r = x.reshape(x.shape[0], 2, x.shape[1] // 2).permute(0, 2, 1)
    x0, x1 = gl.split(x_r)
    x0 = gl.convert_layout(x0, layout, assert_trivial=True)
    x1 = gl.convert_layout(x1, layout, assert_trivial=True)
    return x0, x1


@gluon.jit
def _split2_dim0(x):
    """Dim-0 counterpart of _split2, for the row-wide gather layout where the
    per-lane register repeats live on dim 0."""
    layout: gl.constexpr = x.type.layout
    x_r = x.reshape(2, x.shape[0] // 2, x.shape[1]).permute(1, 2, 0)
    x0, x1 = gl.split(x_r)
    x0 = gl.convert_layout(x0, layout, assert_trivial=True)
    x1 = gl.convert_layout(x1, layout, assert_trivial=True)
    return x0, x1


@gluon.jit
def _split_ax(x, AXIS: gl.constexpr):
    if AXIS == 1:
        a, b = _split2(x)
    else:
        a, b = _split2_dim0(x)
    return a, b


@gluon.jit
def _join2(a, b, layout: gl.constexpr):
    """Inverse of _split2: two [A, B] -> [A, 2B] (a = columns [0, B)) in layout.
    Stays in-lane when the joined column bit is a register repeat of layout,
    but join interleaves elements, so sub-dword types pay a v_perm repack
    (bf16: cheap; u8: measured +9% on DSV4_BIG when the gather was joined)."""
    j = gl.join(a, b).permute(0, 2, 1).reshape(a.shape[0], 2 * a.shape[1])
    return gl.convert_layout(j, layout)


@gluon.jit
def _join8(b0, b1, b2, b3, b4, b5, b6, b7, layout: gl.constexpr):
    """Eight [A, B] column blocks -> [A, 8B] in layout (see _join2)."""
    return _join2(
        _join2(_join2(b0, b1, layout), _join2(b2, b3, layout), layout),
        _join2(_join2(b4, b5, layout), _join2(b6, b7, layout), layout),
        layout,
    )


@gluon.jit
def _scaled_upcast_asm(x16, e_u8, W8: gl.constexpr, out_l: gl.constexpr):
    """[BLOCK_K, W8/2] int16 (4 packed fp8) + raw E8M0 byte -> [BLOCK_K, W8] bf16.

    The hardware reads only bits [30:23] of the scale operand, i.e. bits [14:7]
    of its high half, so a 16-bit e << 7 lands the exponent where an f32
    e << 23 would and costs one register instead of two. The scale is a power of
    two, so this stays bit-identical to the unfused convert + multiply."""

    _DEQ_LO: gl.constexpr = gl.constexpr("v_cvt_scalef32_pk_bf16_fp8 $0, $1, $2")
    _DEQ_HI: gl.constexpr = gl.constexpr(
        "v_cvt_scalef32_pk_bf16_fp8 $0, $1, $2 op_sel:[1,0,0]"
    )
    _DEQ_CONS: gl.constexpr = gl.constexpr("=v,v,v")
    sc16 = e_u8.to(gl.uint16) << 7
    lo = gl.inline_asm_elementwise(
        _DEQ_LO, _DEQ_CONS, [x16, sc16], dtype=gl.bfloat16, is_pure=True, pack=2
    )
    hi = gl.inline_asm_elementwise(
        _DEQ_HI, _DEQ_CONS, [x16, sc16], dtype=gl.bfloat16, is_pure=True, pack=2
    )
    # Flat order is 4i + 2*lohi + s; a lane's int16s are the same 16-byte run
    # the gather used, so the interleave stays lane-local (assert_trivial).
    W16: gl.constexpr = W8 // 2
    lo3 = lo.reshape(lo.shape[0], W16 // 2, 2)
    hi3 = hi.reshape(hi.shape[0], W16 // 2, 2)
    both = gl.join(lo3, hi3).permute(0, 1, 3, 2).reshape(lo.shape[0], W8)
    # Back to the gather layout, or the kv_smem store lowers to narrow ds_writes.
    return gl.convert_layout(both, out_l, assert_trivial=True)


@aggregate
@strip_annotate
class Cfg:
    """Compile-time geometry, layouts, and behavior knobs shared by both segments."""

    # geometry
    BLOCK_M: gl.constexpr
    BLOCK_K: gl.constexpr
    KV_DIM: gl.constexpr  # KV buffer width = LDS tile width = V width (pow-2)
    ROPE_DIM: gl.constexpr  # rope buffer width when ROPE_SEPARATE, else the
    # bf16 tail width inside the KV buffer (DSv4 packed)
    ROPE_L: gl.constexpr  # rope buffer layout width. ROPE_DIM, or a stand-in
    # when there is no rope at all.
    ROPE_SEPARATE: gl.constexpr  # False: rope inside the KV buffer. True: a
    # K-only second buffer, QK contracts over KV_DIM + ROPE_DIM.
    QK_DIM: gl.constexpr  # q row width: KV_DIM (+ ROPE_DIM if separate)
    MFMA_K: gl.constexpr
    NUM_WARPS: gl.constexpr
    N_WARPS: gl.constexpr  # warps along the dots' N (keys for QK)
    GATHER_TW1: gl.constexpr
    GSPT: gl.constexpr  # elements per lane per gathered row span
    SCL_DWORD: gl.constexpr  # page pitch 4-aligned: exponents readable as dwords
    LDS_PAD: gl.constexpr
    # behavior knobs
    UNI_TILE: gl.constexpr
    HAS_INVALID: gl.constexpr
    HEAD_ALIGNED: gl.constexpr
    IDX_BUFFER_LOAD: gl.constexpr
    FP8_MFMA: gl.constexpr  # "fp8_scalar" only: feed the matrix core the cache's
    # own fp8 instead of dequantizing to bf16
    # fp8 encoding of the cache, q and the dot operands: e4m3fnuz (gfx942's native,
    # which its fp8 MFMA reads) or OCP e4m3 (gfx950's)
    FP8_FNUZ: gl.constexpr
    FP8_TY: gl.constexpr
    FP8_MAX: gl.constexpr
    # fp8 PV dots quantize p * P_SCALE, so small probabilities do not flush to
    # zero; the epilogue divides it back out with the V-side scale.
    P_SCALE: gl.constexpr
    # Cache policy per load site
    GATHER_CACHE: gl.constexpr
    IDX_CACHE: gl.constexpr
    # Gather straight into LDS (no register staging). FP8_MFMA only: the bf16 path
    # stages dequantized values, which pass through registers by definition.
    # Single-buffered, the launcher decides when it is on.
    ASYNC_LDS: gl.constexpr
    RELAXED_LOAD: gl.constexpr  # read LDS with the syncedViaAsyncWait hint
    ROPE_VEC: gl.constexpr  # bytes per lane in the rope buffer's copy
    SLOT_U32: gl.constexpr  # pitches < 16 MB; -1 sentinels are clamped before the split
    UNPEEL: gl.constexpr  # the last tile runs in the loop body, not a peeled copy
    # operator layouts
    qk_layout: gl.constexpr
    pv_layout: gl.constexpr
    q_layout: gl.constexpr
    k_layout: gl.constexpr
    p_layout: gl.constexpr
    v_layout: gl.constexpr
    # memory layouts
    gather_l: gl.constexpr
    async_l: gl.constexpr
    async_rope_l: gl.constexpr
    slot_a_l: gl.constexpr
    slot_rope_a_l: gl.constexpr
    gather_rope_l: gl.constexpr
    gather16_l: gl.constexpr
    slot_l: gl.constexpr
    blocked_q: gl.constexpr
    kv_shared: gl.constexpr
    Q_LDS: gl.constexpr
    q_shared: gl.constexpr
    rope_shared: gl.constexpr

    @gluon.constexpr_function
    def __init__(
        self,
        BLOCK_M,
        BLOCK_K,
        KV_DIM,
        ROPE_DIM,
        ROPE_SEPARATE,
        NUM_WARPS,
        UNI_TILE,
        HAS_INVALID,
        HEAD_ALIGNED,
        IDX_BUFFER_LOAD,
        FP8_MFMA=False,
        GATHER_CACHE=".cg",
        IDX_CACHE="",
        ASYNC_LDS=False,
        RELAXED_LOAD=True,
        PAD_INTERVAL=1024,
        SLOT_U32=False,
        KV_LDS_PAD=0,
        UNPEEL=False,
        DSV4_WALK=False,
        SCL_DWORD=False,
        STAGED_K32=False,
        BF16_GATHER=False,
        FP8_FNUZ=False,
    ):
        self.BLOCK_M = gl.constexpr(BLOCK_M)
        self.BLOCK_K = gl.constexpr(BLOCK_K)
        self.KV_DIM = gl.constexpr(KV_DIM)
        self.ROPE_DIM = gl.constexpr(ROPE_DIM)
        self.ROPE_SEPARATE = gl.constexpr(ROPE_SEPARATE)
        self.QK_DIM = gl.constexpr(KV_DIM + (ROPE_DIM if ROPE_SEPARATE else 0))
        self.NUM_WARPS = gl.constexpr(NUM_WARPS)
        # Lanes per gathered 512 B row: 32 x 16 B, or 16 x 32 B on the dsv4 walk.
        GATHER_TW1 = 16 if DSV4_WALK else 32
        self.GATHER_TW1 = gl.constexpr(GATHER_TW1)
        # 16 elements is 16 B per lane only for 1-byte rows. bf16 rows at 16 put
        # lanes 32 B apart, a two-way bank conflict on every 128-bit KV-tile store.
        GSPT = (8 if BF16_GATHER else 16) * (32 // GATHER_TW1)
        self.GSPT = gl.constexpr(GSPT)
        self.SCL_DWORD = gl.constexpr(SCL_DWORD)
        LDS_PAD = 16 if FP8_MFMA else 8
        self.LDS_PAD = gl.constexpr(LDS_PAD)
        self.UNI_TILE = gl.constexpr(UNI_TILE)
        self.HAS_INVALID = gl.constexpr(HAS_INVALID)
        self.HEAD_ALIGNED = gl.constexpr(HEAD_ALIGNED)
        self.IDX_BUFFER_LOAD = gl.constexpr(IDX_BUFFER_LOAD)
        self.FP8_MFMA = gl.constexpr(FP8_MFMA)
        self.FP8_FNUZ = gl.constexpr(FP8_FNUZ)
        self.FP8_TY = gl.constexpr(gl.float8e4b8 if FP8_FNUZ else gl.float8e4nv)
        self.FP8_MAX = gl.constexpr(240.0 if FP8_FNUZ else 448.0)
        # p <= 1, so 128 keeps p * P_SCALE under fnuz's 240 and is exact.
        self.P_SCALE = gl.constexpr(128.0 if FP8_FNUZ else 1.0)
        self.GATHER_CACHE = gl.constexpr(GATHER_CACHE)
        self.IDX_CACHE = gl.constexpr(IDX_CACHE)
        self.ASYNC_LDS = gl.constexpr(ASYNC_LDS)
        self.RELAXED_LOAD = gl.constexpr(RELAXED_LOAD)
        self.SLOT_U32 = gl.constexpr(SLOT_U32)
        self.UNPEEL = gl.constexpr(UNPEEL)
        ROPE_VEC = 16
        self.ROPE_VEC = gl.constexpr(ROPE_VEC)
        # bf16 dots on 16x16x32 (gfx950's full rate) on the dsv4 and STAGED_K32 walks.
        MFMA_K = 32 if FP8_MFMA or DSV4_WALK or STAGED_K32 else 16
        self.MFMA_K = gl.constexpr(MFMA_K)
        # fnuz fp8 operands only have CDNA3 (version 3) matrix-core intrinsics.
        MFMA_VERSION = 3 if FP8_MFMA and FP8_FNUZ else 4

        # Warps tile N; past 16 heads they also tile M, 16 heads per warp.
        M_WARPS = max(1, min(BLOCK_M // 16, NUM_WARPS))
        # 64-head dsv4 bf16 tiles at 8 warps: [2, 4] instead of [4, 2] halves the
        # V tile each warp reads per PV (V is the largest LDS read stream); QK and
        # PV keep one layout, so the softmax row-vector converts stay no-ops.
        # Measured on case_01: 2.320 -> 2.251 ms, VGPRs 232 -> 244, no spills.
        if (
            DSV4_WALK
            and BLOCK_M == 64
            and KV_DIM == 512
            and not FP8_MFMA
            and not ASYNC_LDS
            and NUM_WARPS == 8
        ):
            M_WARPS = 2
        self.N_WARPS = gl.constexpr(NUM_WARPS // M_WARPS)
        self.qk_layout = gl.constexpr(
            gl.amd.AMDMFMALayout(
                version=MFMA_VERSION,
                instr_shape=[16, 16, MFMA_K],
                transposed=True,
                warps_per_cta=[M_WARPS, NUM_WARPS // M_WARPS],
            )
        )
        self.pv_layout = gl.constexpr(
            gl.amd.AMDMFMALayout(
                version=MFMA_VERSION,
                instr_shape=[16, 16, MFMA_K],
                transposed=True,
                warps_per_cta=[M_WARPS, NUM_WARPS // M_WARPS],
            )
        )
        KW = MFMA_K // 2
        # 64-head dsv4 bf16 tiles: k_width 8 makes each lane's Q / K operand read a
        # single 16 B b128 (column 8*(lane/16)) instead of a 32 B pair, which the
        # WIDE_PAD q / kv pads below spread over all banks.
        QK_KW8 = DSV4_WALK and BLOCK_M == 64 and KV_DIM == 512 and not FP8_MFMA
        QKW = 8 if QK_KW8 else KW
        self.q_layout = gl.constexpr(gl.DotOperandLayout(0, self.qk_layout, QKW))
        self.k_layout = gl.constexpr(gl.DotOperandLayout(1, self.qk_layout, QKW))
        self.p_layout = gl.constexpr(gl.DotOperandLayout(0, self.pv_layout, KW))
        self.v_layout = gl.constexpr(gl.DotOperandLayout(1, self.pv_layout, KW))

        # GSPT bytes per lane: one 128-bit load, two on the 16-lane gather.
        self.gather_l = gl.constexpr(
            gl.BlockedLayout(
                size_per_thread=[1, GSPT],
                threads_per_warp=[64 // GATHER_TW1, GATHER_TW1],
                warps_per_cta=[NUM_WARPS, 1],
                order=[1, 0],
            )
        )
        # One warp already covers all rope columns; warps on dim 1 would
        # re-gather the same tile NUM_WARPS times.
        self.gather_rope_l = gl.constexpr(
            gl.BlockedLayout(
                size_per_thread=[1, 8],
                threads_per_warp=[8, 8],
                warps_per_cta=[NUM_WARPS, 1],
                order=[1, 0],
            )
        )
        # gather_l over 2-byte elements (the int16 view _scaled_upcast_asm reads).
        self.gather16_l = gl.constexpr(
            gl.BlockedLayout(
                size_per_thread=[1, GSPT // 2],
                threads_per_warp=[64 // GATHER_TW1, GATHER_TW1],
                warps_per_cta=[NUM_WARPS, 1],
                order=[1, 0],
            )
        )
        self.slot_l = gl.constexpr(gl.SliceLayout(1, self.gather_l.value))
        self.blocked_q = gl.constexpr(
            gl.BlockedLayout(
                size_per_thread=[1, 8],
                threads_per_warp=[8, 8],
                warps_per_cta=[1, NUM_WARPS],
                order=[1, 0],
            )
        )
        # 64-head dsv4 tiles: a 512-wide row padded 8 per 128 has a 272-dword pitch
        # (16 mod 64 banks), so rows r and r+4 start on the same bank. With the
        # k_width-8 Q / K operand reads (one b128 per lane at column 8*(lane/16)), an
        # extra 16 every 8 rows (row starts 16r + 8(r/8) mod 64) spreads the K and Q
        # reads over all banks. Measured on case_01 (SQ_LDS_BANK_CONFLICT): the q pad
        # sets the Q-read conflicts (-31% vs [[128,8],[2048,8]]); every kv pad in
        # this family ties, while [[128,8]] alone or other intervals add conflicts.
        # The kv pad's extra 16 every 16 rows breaks the r / r+19 aliasing of the
        # transposed V reads (ds_read_b64_tr_b16): case_01 2.432 -> 2.320 ms and
        # LDS bank conflicts ~25% -> ~8% of LDS active cycles. [2048, 16] in place
        # of [4096, 16] and the same term on q_pad measured no better.
        WIDE_PAD = DSV4_WALK and BLOCK_M == 64 and KV_DIM == 512
        if DSV4_WALK:
            # Pad 8 (16 B, keeps 128-bit accesses aligned) every 128 elements: spreads
            # the 64 B-per-lane row stores and the 16x16x32 K / V reads over the banks.
            kv_pad = [[128, 8], [4096, 16], [8192, 16]] if WIDE_PAD else [[128, 8]]
            self.kv_shared = gl.constexpr(
                gl.PaddedSharedLayout.with_identity_for(
                    kv_pad, [BLOCK_K, KV_DIM], [1, 0]
                )
            )
        elif STAGED_K32 and not FP8_MFMA:
            # Stores of 32 B per lane, 32 lanes per row: pad 8 every 256 and 64 every
            # 8,192 (16 rows) for conflict-free 16x16x32 V reads.
            self.kv_shared = gl.constexpr(
                gl.PaddedSharedLayout.with_identity_for(
                    [[256, 8], [8192, 64]], [BLOCK_K, KV_DIM], [1, 0]
                )
            )
        else:
            # Row pitch (KV_DIM + LDS_PAD) decides which banks the transposed K
            # read (walks down a column) lands on. KV_LDS_PAD 16 removes those
            # conflicts; it only pays when the loop is LDS-bound.
            self.kv_shared = gl.constexpr(
                gl.PaddedSharedLayout.with_identity_for(
                    [[KV_DIM, KV_LDS_PAD or LDS_PAD]], [BLOCK_K, KV_DIM], [1, 0]
                )
            )
        # 64-head programs with bf16 dots keep Q in LDS (one copy per program); a
        # separate rope part stays in registers.
        Q_LDS = BLOCK_M >= 64 and not FP8_MFMA
        self.Q_LDS = gl.constexpr(Q_LDS)
        # Q only has the 16-row b128 read; same 8-row term as kv (see above).
        q_pad = [[128, 8], [4096, 16]] if WIDE_PAD else [[128, 8]]
        self.q_shared = gl.constexpr(
            gl.PaddedSharedLayout.with_identity_for(
                q_pad, [BLOCK_M, KV_DIM], [1, 0]
            )
        )
        # The rope buffer (K-only) exists when ROPE_SEPARATE, dead otherwise.
        # compiler removes the dead code, so no side effect beyond eliminating errors
        ROPE_L = ROPE_DIM if ROPE_DIM > 0 else 64
        self.ROPE_L = gl.constexpr(ROPE_L)
        self.rope_shared = gl.constexpr(
            gl.PaddedSharedLayout.with_identity_for(
                [[ROPE_L, LDS_PAD]], [BLOCK_K, ROPE_L], [1, 0]
            )
        )

        AVEC = 16  # 128-bit LDS-DMA
        ATW = KV_DIM // AVEC
        self.async_l = gl.constexpr(
            gl.BlockedLayout(
                size_per_thread=[1, AVEC],
                threads_per_warp=[64 // ATW, ATW],
                warps_per_cta=[NUM_WARPS, 1],
                order=[1, 0],
            )
        )
        RTW = ROPE_L // ROPE_VEC
        self.async_rope_l = gl.constexpr(
            gl.BlockedLayout(
                size_per_thread=[1, ROPE_VEC],
                threads_per_warp=[64 // RTW, RTW],
                warps_per_cta=[NUM_WARPS, 1],
                order=[1, 0],
            )
        )
        self.slot_a_l = gl.constexpr(gl.SliceLayout(1, self.async_l.value))
        self.slot_rope_a_l = gl.constexpr(gl.SliceLayout(1, self.async_rope_l.value))
        if ASYNC_LDS:
            self.kv_shared = gl.constexpr(
                gl.PaddedSharedLayout.with_identity_for(
                    [[PAD_INTERVAL, LDS_PAD]], [BLOCK_K, KV_DIM], [1, 0]
                )
            )
            # 64 * ROPE_VEC is this buffer's warp run: the smallest legal interval.
            self.rope_shared = gl.constexpr(
                gl.PaddedSharedLayout.with_identity_for(
                    [[64 * ROPE_VEC, LDS_PAD]], [BLOCK_K, ROPE_L], [1, 0]
                )
            )


@aggregate
@strip_annotate
class Fmt:
    """Compile-time description of one segment's cache format."""

    # "bf16" | "fp8_scalar" | "fp8_g64"
    # | "fp8_dsv4_mla" (584 B/token) | "fp8_dsv32_mla" (656 B/token)
    KIND: gl.constexpr
    IS_FP8: gl.constexpr  # pipeline select: prefetched fp8 loop vs bf16 loop
    BLOCK_SIZE: gl.constexpr
    USE_BUFFER_LOAD: gl.constexpr
    # dsv4 E8M0 dequant: "none" | "upcast" | "asm" (gathers the int16 view)
    DEQ: gl.constexpr
    NOPE_CHUNK: gl.constexpr
    CHUNK_AXIS: gl.constexpr
    NOPE_DIM: gl.constexpr  # fp8 payload width (448 dsv4; KV_DIM elsewhere)
    GROUP: gl.constexpr  # scale group width (64 dsv4/uniform, 128 dsmla)
    NG: gl.constexpr  # scale groups per row (KV_DIM // GROUP)
    NARROW_SCALE: gl.constexpr
    scl_l: gl.constexpr
    # packed-row addressing constants (element units named in the suffix)
    TOK_U8: gl.constexpr  # bytes per token row inside a block (576 / 656)
    TOK_U16: gl.constexpr  # the same row in bf16-view units
    ROPE_U16_OFF: gl.constexpr  # bf16-view offset of the rope tail in a row
    SCL_TRAILER_U8: gl.constexpr  # dsv4: scale bytes per token in the block trailer
    TOK_F32: gl.constexpr  # dsmla: f32-view stride per token row
    SCL_F32_OFF: gl.constexpr  # dsmla: f32-view offset of the group scales
    TOK_EL: gl.constexpr  # flat formats: cache elements per token row

    @gluon.constexpr_function
    def __init__(
        self,
        cfg,
        KIND,
        BLOCK_SIZE,
        USE_BUFFER_LOAD,
        DEQ,
        NOPE_DIM,
        NOPE_CHUNK,
        CHUNK_AXIS,
    ):
        self.KIND = gl.constexpr(KIND)
        self.IS_FP8 = gl.constexpr(KIND != "bf16")
        self.BLOCK_SIZE = gl.constexpr(BLOCK_SIZE)
        self.USE_BUFFER_LOAD = gl.constexpr(USE_BUFFER_LOAD)
        self.DEQ = gl.constexpr(DEQ if KIND == "fp8_dsv4_mla" else "none")
        self.NOPE_CHUNK = gl.constexpr(NOPE_CHUNK)
        self.CHUNK_AXIS = gl.constexpr(CHUNK_AXIS)
        self.NOPE_DIM = gl.constexpr(NOPE_DIM)

        KV_DIM = cfg.KV_DIM.value
        ROPE_DIM = cfg.ROPE_DIM.value
        GROUP = 128 if KIND == "fp8_dsv32_mla" else 64
        NG = KV_DIM // GROUP
        self.GROUP = gl.constexpr(GROUP)
        self.NG = gl.constexpr(NG)
        # 3-D companion of gather_l for _scale_load: dim 1 carries the NG scale
        # groups, dim 2 the columns inside a group, so the [BLOCK_K, NG, GROUP]
        # -> 2-D reshape reproduces gather_l exactly. Legal only when a group's
        # columns fill whole threads.
        GSPT = cfg.GSPT.value
        TW1 = cfg.GATHER_TW1.value
        NARROW_SCALE = TW1 % NG == 0 and GSPT * (TW1 // NG) == GROUP
        self.NARROW_SCALE = gl.constexpr(NARROW_SCALE)
        scl_l3 = gl.BlockedLayout(
            size_per_thread=[1, 1, GSPT],
            threads_per_warp=[
                64 // TW1,
                NG if NARROW_SCALE else 1,
                (TW1 // NG) if NARROW_SCALE else TW1,
            ],
            warps_per_cta=[cfg.NUM_WARPS.value, 1, 1],
            order=[2, 1, 0],
        )
        self.scl_l = gl.constexpr(gl.SliceLayout(2, scl_l3))

        # dsv4 row: [NOPE_DIM fp8 | ROPE_DIM bf16] + 8 B UE8M0 per token after
        # the block; dsmla row: [KV_DIM fp8 | NG f32 | ROPE_DIM bf16] inline.
        if KIND == "fp8_dsv4_mla":
            TOK_U8 = NOPE_DIM + 2 * ROPE_DIM  # 448 + 128 = 576
        elif KIND == "fp8_dsv32_mla":
            TOK_U8 = KV_DIM + 4 * NG + 2 * ROPE_DIM  # 512 + 16 + 128 = 656
        else:
            TOK_U8 = 0
        self.TOK_U8 = gl.constexpr(TOK_U8)
        self.TOK_U16 = gl.constexpr(TOK_U8 // 2)
        self.ROPE_U16_OFF = gl.constexpr(
            (NOPE_DIM // 2) if KIND == "fp8_dsv4_mla" else ((KV_DIM + 4 * NG) // 2)
        )
        self.SCL_TRAILER_U8 = gl.constexpr(8)
        self.TOK_F32 = gl.constexpr(TOK_U8 // 4)
        self.SCL_F32_OFF = gl.constexpr(KV_DIM // 4)
        # Flat formats gather in cache elements: KV_DIM wide, plus the appended
        # rope when the geometry separates it.
        self.TOK_EL = gl.constexpr(
            KV_DIM + (ROPE_DIM if cfg.ROPE_SEPARATE.value and KIND != "fp8_g64" else 0)
        )


@aggregate
@strip_annotate
class Seg:
    """Runtime context of one segment. Pointer roles by format ("--" = unused
    duplicate):

        KIND             cache_ptr   alt_ptr                 scl_ptr
        bf16             --          bf16 cache              --
        fp8_scalar       u8 cache    --                      f32 scalar k_scale
        fp8_g64          u8 cache    f32 per-64 kv_scales    --
        fp8_dsv4_mla     u8 cache    bf16 view of the cache  --
        fp8_dsv32_mla    u8 cache    bf16 view (rope tail)   f32 view (scales)
    """

    fmt: Fmt
    cache_ptr: gl.tensor
    alt_ptr: gl.tensor
    scl_ptr: gl.tensor
    indices_ptr: gl.tensor
    seg_start: gl.tensor
    cs0: gl.tensor
    num_rows: gl.tensor
    target: gl.tensor  # HAS_INVALID: the slot invalid lanes gather

    @gluon.constexpr_function
    def __init__(
        self,
        fmt,
        cache_ptr,
        alt_ptr,
        scl_ptr,
        indices_ptr,
        seg_start,
        cs0,
        num_rows,
        target,
    ):
        self.fmt = fmt
        self.cache_ptr = cache_ptr
        self.alt_ptr = alt_ptr
        self.scl_ptr = scl_ptr
        self.indices_ptr = indices_ptr
        self.seg_start = seg_start
        self.cs0 = cs0
        self.num_rows = num_rows
        self.target = target


@gluon.jit
def _deq_store(x_u8, sc, kv_smem, off, cfg, fmt, AXIS: gl.constexpr):
    """Dequant one fp8 slab into kv_smem[:, off:off+W]. Dequant stays in f32
    (gfx950 has no bf16 multiply). sc: raw UE8M0 byte (dsv4), f32 scale
    (uniform/dsmla), or unused ("fp8_scalar": bare fp8 -> bf16 convert)."""
    if fmt.DEQ == "asm":
        # x_u8 is the int16 view here, so it has W8 / 2 columns.
        W8: gl.constexpr = x_u8.shape[1] * 2
        # Adjacent fp8 columns share a scale (groups are even), so dropping
        # every other broadcast column is exact.
        s_even, _ = gl.split(sc.reshape(sc.shape[0], sc.shape[1] // 2, 2))
        s_even = gl.convert_layout(s_even, x_u8.type.layout)
        val = _scaled_upcast_asm(
            x_u8.to(gl.int16, bitcast=True), s_even, W8, cfg.gather_l
        )
        if AXIS == 1:
            kv_smem.slice(off, W8, dim=1).store(val)
        else:
            kv_smem.slice(off, x_u8.shape[0], dim=0).store(val)
    else:
        if fmt.DEQ == "upcast":
            # Upstream fused fp8 x E8M0 -> bf16 upcast; the driver only asks for
            # it when cdna4.scaled_upcast exists, else DEQ="asm" (_scaled_upcast_asm).
            # sc is the raw E8M0 byte, already in x_u8's shape and layout.
            val = gl.amd.cdna4.scaled_upcast(
                x_u8.to(gl.float8e4nv, bitcast=True), sc, gl.bfloat16
            )
        elif fmt.KIND == "fp8_scalar":
            val = _fp8_to_bf16(x_u8, cfg.FP8_TY)
        else:
            gl.static_assert(
                fmt.KIND == "fp8_g64" or fmt.KIND == "fp8_dsv32_mla",
                "fp8_dsv4_mla dequantizes with DEQ upcast or asm",
            )
            val = (_fp8_to_f32(x_u8, cfg.FP8_TY) * sc).to(gl.bfloat16)
        if AXIS == 1:
            kv_smem.slice(off, x_u8.shape[1], dim=1).store(val)
        else:
            kv_smem.slice(off, x_u8.shape[0], dim=0).store(val)


@gluon.jit
def _deq_store_tile(x_u8, sc, kv_smem, cfg, fmt):
    """Dequant a gathered fp8 tile into kv_smem in NOPE_CHUNK-sized pieces
    along CHUNK_AXIS (0 = rows, 1 = columns). The f32 expansion is 4x the fp8
    tile; chunking keeps only 1/pieces of it live (each piece's converts feed
    its ds_writes and die). The splits are register renames (see _split2)."""
    AXIS: gl.constexpr = fmt.CHUNK_AXIS
    NOPE_CHUNK: gl.constexpr = fmt.NOPE_CHUNK
    W: gl.constexpr = x_u8.shape[1] if AXIS == 1 else x_u8.shape[0]
    if NOPE_CHUNK >= W:
        _deq_store(x_u8, sc, kv_smem, 0, cfg, fmt, AXIS)
    else:
        x0, x1 = _split_ax(x_u8, AXIS)
        s0, s1 = _split_ax(sc, AXIS)
        W2: gl.constexpr = W // 2
        if NOPE_CHUNK >= W2:
            _deq_store(x0, s0, kv_smem, 0, cfg, fmt, AXIS)
            _deq_store(x1, s1, kv_smem, W2, cfg, fmt, AXIS)
        else:
            x00, x01 = _split_ax(x0, AXIS)
            s00, s01 = _split_ax(s0, AXIS)
            x10, x11 = _split_ax(x1, AXIS)
            s10, s11 = _split_ax(s1, AXIS)
            W4: gl.constexpr = W // 4
            if NOPE_CHUNK >= W4:
                _deq_store(x00, s00, kv_smem, 0, cfg, fmt, AXIS)
                _deq_store(x01, s01, kv_smem, W4, cfg, fmt, AXIS)
                _deq_store(x10, s10, kv_smem, 2 * W4, cfg, fmt, AXIS)
                _deq_store(x11, s11, kv_smem, 3 * W4, cfg, fmt, AXIS)
            else:
                W8: gl.constexpr = W // 8
                y0, y1 = _split_ax(x00, AXIS)
                t0, t1 = _split_ax(s00, AXIS)
                _deq_store(y0, t0, kv_smem, 0, cfg, fmt, AXIS)
                _deq_store(y1, t1, kv_smem, W8, cfg, fmt, AXIS)
                y0, y1 = _split_ax(x01, AXIS)
                t0, t1 = _split_ax(s01, AXIS)
                _deq_store(y0, t0, kv_smem, 2 * W8, cfg, fmt, AXIS)
                _deq_store(y1, t1, kv_smem, 3 * W8, cfg, fmt, AXIS)
                y0, y1 = _split_ax(x10, AXIS)
                t0, t1 = _split_ax(s10, AXIS)
                _deq_store(y0, t0, kv_smem, 4 * W8, cfg, fmt, AXIS)
                _deq_store(y1, t1, kv_smem, 5 * W8, cfg, fmt, AXIS)
                y0, y1 = _split_ax(x11, AXIS)
                t0, t1 = _split_ax(s11, AXIS)
                _deq_store(y0, t0, kv_smem, 6 * W8, cfg, fmt, AXIS)
                _deq_store(y1, t1, kv_smem, 7 * W8, cfg, fmt, AXIS)


@gluon.jit
def _read_slots_at(cfg, base, off, mask=None):
    """Slot ids base[off], base = indices_ptr + the segment's start."""
    if mask is None:
        if cfg.IDX_BUFFER_LOAD:
            r = gl.amd.cdna4.buffer_load(ptr=base, offsets=off, cache=cfg.IDX_CACHE)
        else:
            r = gl.load(base + off, cache_modifier=cfg.IDX_CACHE)
    else:
        if cfg.IDX_BUFFER_LOAD:
            r = gl.amd.cdna4.buffer_load(
                ptr=base, offsets=off, mask=mask, other=0, cache=cfg.IDX_CACHE
            )
        else:
            r = gl.load(base + off, mask=mask, other=0, cache_modifier=cfg.IDX_CACHE)
    return r


@gluon.jit
def _read_slots(cfg, seg, off):
    return _read_slots_at(cfg, seg.indices_ptr + seg.seg_start, off)


@gluon.jit
def _split_slot(cfg, slot, BLOCK_SIZE: gl.constexpr):
    if cfg.SLOT_U32:
        slot = slot.to(gl.uint32)
    return (slot // BLOCK_SIZE).to(gl.int32), (slot % BLOCK_SIZE).to(gl.int32)


@gluon.jit
def _slots(
    cfg,
    seg,
    k_pos,
    hi,
    num_rows,
    MASKED: gl.constexpr,
    UNI_TILE: gl.constexpr = False,
):
    """Index-list read -> (block, pos, valid), in whatever layout k_pos carries.
    A masked gl.load predicates on exec while a masked buffer_load folds the
    mask into the offset, so the unmasked paths clamp the read in-range and
    mask the score instead (UNI_TILE); -1 sentinels gather seg.target."""
    indices_ptr = seg.indices_ptr
    seg_start = seg.seg_start
    BLOCK_SIZE: gl.constexpr = seg.fmt.BLOCK_SIZE
    HAS_INVALID: gl.constexpr = cfg.HAS_INVALID
    IDX_BUFFER_LOAD: gl.constexpr = cfg.IDX_BUFFER_LOAD
    if MASKED:
        in_range = k_pos < hi
        if IDX_BUFFER_LOAD:
            slot = gl.amd.cdna4.buffer_load(
                ptr=indices_ptr + seg_start,
                offsets=k_pos,
                mask=in_range,
                other=-1,
                cache=cfg.IDX_CACHE,
            )
        else:
            slot = gl.load(
                indices_ptr + seg_start + k_pos,
                mask=in_range,
                other=-1,
                cache_modifier=cfg.IDX_CACHE,
            )
        valid = in_range & (slot >= 0) & (slot < num_rows)
        slot = gl.where(valid, slot, 0)
    else:
        # hi >= 1 whenever UNI_TILE runs (guarded by n_full > 0).
        off = gl.minimum(k_pos, hi - 1) if UNI_TILE else k_pos
        slot = _read_slots(cfg, seg, off)
        valid = (k_pos < hi) if UNI_TILE else (slot >= 0)
        if HAS_INVALID:
            if UNI_TILE:
                valid = valid & (slot >= 0)
            # Invalid lanes gather a key this range attends anyway, so no load
            # needs a mask and the score mask drops them. Slot 0 is not safe:
            # it can hold NaN (the null block), which 0 * NaN carries into V.
            slot = gl.where(valid, slot, seg.target)
    block, pos = _split_slot(cfg, slot, BLOCK_SIZE)
    return block, pos, valid


@gluon.jit
def _first_valid_slot(cfg, seg, target, k, hi):
    """While target < 0, read the slot ids from k on a tile at a time: the
    largest id of the first tile holding a valid one, or -1."""
    SEARCH_L: gl.constexpr = gl.BlockedLayout([1], [64], [cfg.NUM_WARPS], [0])
    rng_s = gl.arange(0, cfg.BLOCK_K, layout=SEARCH_L)
    while (target < 0) & (k < hi):
        first = _read_slots(cfg, seg, gl.minimum(k + rng_s, hi - 1))
        target = gl.max(first, axis=0)
        k += cfg.BLOCK_K
    return target


@gluon.jit
def _with_target(seg, target):
    """seg with the slot its -1 sentinels gather."""
    return Seg(
        seg.fmt,
        seg.cache_ptr,
        seg.alt_ptr,
        seg.scl_ptr,
        seg.indices_ptr,
        seg.seg_start,
        seg.cs0,
        seg.num_rows,
        target,
    )


@gluon.jit
def _qk_scores(cfg, q_dot, q_rope_dot, kv_smem, rope_smem):
    """QK scores for one tile; ROPE_SEPARATE chains a second MFMA over the rope
    buffer (MFMA accumulates natively, so KV_DIM + ROPE_DIM is two dots)."""
    S = gl.zeros([cfg.BLOCK_M, cfg.BLOCK_K], gl.float32, layout=cfg.qk_layout)
    if cfg.Q_LDS:
        # 128-dim chunks of Q and the matching K slice (one chunk below 128).
        QC: gl.constexpr = min(128, cfg.KV_DIM)
        gl.static_assert(cfg.KV_DIM % QC == 0, "Q_LDS chunks must tile KV_DIM")
        for c in gl.static_range(cfg.KV_DIM // QC):
            q_c = q_dot.slice(c * QC, QC, dim=1).load(cfg.q_layout)
            k_c = kv_smem.slice(c * QC, QC, dim=1).permute([1, 0]).load(cfg.k_layout)
            S = gl.amd.cdna4.mfma(q_c, k_c, S)
    else:
        if cfg.ASYNC_LDS and cfg.RELAXED_LOAD:
            # the async_wait already ordered the copy; stops the backend re-inserting
            # a conservative vmcnt(0) before every LDS read
            k = gl.amd.cdna4.async_copy.load_shared_relaxed(
                kv_smem.permute([1, 0]), cfg.k_layout
            )
        else:
            k = kv_smem.permute([1, 0]).load(cfg.k_layout)  # [KV_DIM, BLOCK_K]
        if cfg.ASYNC_LDS:
            k = k.to(cfg.FP8_TY, bitcast=True)  # raw cache bytes; layout-preserving
        S = gl.amd.cdna4.mfma(q_dot, k, S)
    if cfg.ROPE_SEPARATE:
        if cfg.ASYNC_LDS and cfg.RELAXED_LOAD:
            k_rope = gl.amd.cdna4.async_copy.load_shared_relaxed(
                rope_smem.permute([1, 0]), cfg.k_layout
            )
        else:
            k_rope = rope_smem.permute([1, 0]).load(cfg.k_layout)
        if cfg.ASYNC_LDS:
            k_rope = k_rope.to(cfg.FP8_TY, bitcast=True)
        S = gl.amd.cdna4.mfma(q_rope_dot, k_rope, S)
    return S


@gluon.jit
def _tile_rows(cfg, seg, k_start, seg_hi, k_rng, ROPE: gl.constexpr):
    """Per-token row offsets for one tile, in k_rng's layout. Clamped like UNI_TILE
    (the score mask kills the duplicate), so an over-fetched tile is addressable."""
    fmt = seg.fmt
    cs0 = seg.cs0
    if not fmt.USE_BUFFER_LOAD:
        cs0 = cs0.to(gl.int64)  # >2 GB cache: 64-bit gather offsets
    bg, pg, _ = _slots(cfg, seg, k_start + k_rng, seg_hi, 0, False, cfg.UNI_TILE)
    row = bg * cs0 + pg * fmt.TOK_EL
    if ROPE:
        row = row + cfg.KV_DIM
    return row


@gluon.jit
def _copy_lds_buffer(
    seg, dst, row, col, USE_BUFFER_LOAD: gl.constexpr, CACHE: gl.constexpr
):
    """One LDS buffer of one tile, global -> LDS, no register staging."""
    if USE_BUFFER_LOAD:
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            dst,
            seg.cache_ptr,
            row.to(gl.int32)[:, None] + col.to(gl.int32)[None, :],
            cache_modifier=CACHE,
        )
    else:
        row_ptr = seg.cache_ptr + row.to(gl.int64)
        gl.amd.cdna4.async_copy.global_load_to_shared(
            dst, row_ptr[:, None] + col[None, :], cache_modifier=CACHE
        )


@gluon.jit
def _copy_tile(cfg, seg, kv_smem, rope_smem, row_l, row_r, offs_l, offs_r):
    """One commit group = one tile (both buffers), so wait_group counts tiles."""
    _copy_lds_buffer(
        seg, kv_smem, row_l, offs_l, seg.fmt.USE_BUFFER_LOAD, cfg.GATHER_CACHE
    )
    if cfg.ROPE_SEPARATE:
        _copy_lds_buffer(
            seg, rope_smem, row_r, offs_r, seg.fmt.USE_BUFFER_LOAD, cfg.GATHER_CACHE
        )
    gl.amd.cdna4.async_copy.commit_group()


@gluon.jit
def _async_segment(
    cfg,
    seg,
    q_dot,
    q_rope_dot,
    lo,
    hi,
    m_i,
    l_i,
    acc,
    head_mask,
    qk_scale,
    v_scale,
    kv_smem,
    rope_smem,
):
    """Direct-to-LDS tile walk, one LDS buffer.

    vmcnt is one in-order FIFO, so the wait goes before any plain load in the body: a
    plain load outstanding past the newest copy group would drag wait_group into
    waiting for that copy too. The body has no masked variant: the slot read is
    clamped and the partial tail falls out of the score mask (UNI_TILE).
    """
    BK: gl.constexpr = cfg.BLOCK_K
    offs_l = gl.arange(0, cfg.KV_DIM, layout=gl.SliceLayout(0, cfg.async_l))
    offs_r = gl.arange(0, cfg.ROPE_L, layout=gl.SliceLayout(0, cfg.async_rope_l))
    rng_l = gl.arange(0, BK, layout=cfg.slot_a_l)
    rng_r = gl.arange(0, BK, layout=cfg.slot_rope_a_l)
    n_full = (hi - lo + BK - 1) // BK
    for i in range(n_full):
        _copy_tile(
            cfg,
            seg,
            kv_smem,
            rope_smem,
            _tile_rows(cfg, seg, lo + i * BK, hi, rng_l, False),
            _tile_rows(cfg, seg, lo + i * BK, hi, rng_r, True),
            offs_l,
            offs_r,
        )
        gl.amd.cdna4.async_copy.wait_group(0)
        m_i, l_i, acc = _qkpv_lds(
            cfg,
            seg,
            None,
            q_dot,
            q_rope_dot,
            m_i,
            l_i,
            acc,
            head_mask,
            qk_scale,
            v_scale,
            kv_smem,
            rope_smem,
            lo + i * BK,
            hi,
        )
    return m_i, l_i, acc


# ---------------------------------------------------------------------------
# Prefetched fp8 pipeline: _gather_full issues tile N+1's loads while _qkpv
# stages and dots tile N.
# ---------------------------------------------------------------------------


@gluon.jit
def _gather_full(
    cfg,
    seg,
    k_start,
    seg_hi,
    offs_full,
    offs_rope,
    k_rng_slot,
    k_rng_rope,
):
    """Gather one full fp8 tile, split from the LDS-write/MFMA so it issues an
    iteration early. The prefetch stays in raw fp8: dequantizing here would
    double the loop-carried registers, so the consumer dequants in chunks.
    Returns (x, sc, k_rope, valid); unused slots carry a duplicate DCE removes.
    fp8_dsv4_mla segments take _dsv4_segment instead."""
    fmt = seg.fmt
    cs0 = seg.cs0
    if not fmt.USE_BUFFER_LOAD:
        cs0 = cs0.to(gl.int64)  # >2 GB cache: 64-bit gather offsets
    bg, pg, valid = _slots(
        cfg,
        seg,
        k_start + k_rng_slot,
        seg_hi,  # hi: unused unless UNI_TILE
        0,
        False,
        cfg.UNI_TILE,
    )
    if fmt.KIND == "fp8_g64":
        NGRP: gl.constexpr = cfg.KV_DIM // 64
        x_u8 = _cache_load(
            seg.cache_ptr,
            bg * cs0 + pg * cfg.KV_DIM,
            offs_full,
            fmt.USE_BUFFER_LOAD,
            CACHE=cfg.GATHER_CACHE,
        )
        sc = _cache_load(
            seg.alt_ptr,
            bg * NGRP,
            offs_full // 64,
            fmt.USE_BUFFER_LOAD,
            CACHE=cfg.GATHER_CACHE,
        )
        k_rope = x_u8  # no rope side-channel -> DCE'd
    elif fmt.KIND == "fp8_scalar":
        # Per-tensor scale is folded outside the loop (qk_scale / p), so this
        # is a bare gather; the K-only rope tail follows when separated.
        x_u8 = _cache_load(
            seg.cache_ptr,
            bg * cs0 + pg * fmt.TOK_EL,
            offs_full,
            fmt.USE_BUFFER_LOAD,
            CACHE=cfg.GATHER_CACHE,
        )
        sc = x_u8  # no scale vector -> DCE'd
        if cfg.ROPE_SEPARATE:
            bgr, pgr, _ = _slots(
                cfg,
                seg,
                k_start + k_rng_rope,
                seg_hi,
                0,
                False,
                cfg.UNI_TILE,
            )
            k_rope = _cache_load(
                seg.cache_ptr,
                bgr * cs0 + pgr * fmt.TOK_EL + cfg.KV_DIM,
                offs_rope,
                fmt.USE_BUFFER_LOAD,
                CACHE=cfg.GATHER_CACHE,
            )
        else:
            k_rope = x_u8  # rope lives inside the KV buffer -> DCE'd
    else:
        gl.static_assert(
            fmt.KIND == "fp8_dsv32_mla", "fp8_dsv4_mla takes _dsv4_segment"
        )
        nope_row = bg * cs0 + pg * fmt.TOK_U8
        scl_row = bg * (cs0 // 4) + pg * fmt.TOK_F32 + fmt.SCL_F32_OFF
        # Scales issue before the bulk fp8: vmcnt is one in-order FIFO, so
        # issued last they would stall the first dequant piece behind every
        # data load as well.
        if fmt.NARROW_SCALE and not fmt.USE_BUFFER_LOAD:
            sc = _scale_load(
                seg.scl_ptr,
                scl_row,
                scl_row,
                fmt.USE_BUFFER_LOAD,
                cfg.gather_l,
                fmt.scl_l,
                fmt.NG,
                cfg.KV_DIM,
                False,
                0.0,
                CACHE=cfg.GATHER_CACHE,
            )
        else:
            sc = _cache_load(
                seg.scl_ptr,
                scl_row,
                offs_full // fmt.GROUP,
                fmt.USE_BUFFER_LOAD,
                CACHE=cfg.GATHER_CACHE,
            )
        x_u8 = _cache_load(
            seg.cache_ptr,
            nope_row,
            offs_full,
            fmt.USE_BUFFER_LOAD,
            CACHE=cfg.GATHER_CACHE,
        )
        bgr, pgr, _ = _slots(
            cfg,
            seg,
            k_start + k_rng_rope,
            seg_hi,
            0,
            False,
            cfg.UNI_TILE,
        )
        k_rope = _cache_load(
            seg.alt_ptr,
            bgr * (cs0 // 2) + pgr * fmt.TOK_U16 + fmt.ROPE_U16_OFF,
            offs_rope,
            fmt.USE_BUFFER_LOAD,
            CACHE=cfg.GATHER_CACHE,
        )
    return x_u8, sc, k_rope, valid


@gluon.jit
def _stage(cfg, seg, x_u8, sc, k_rope, kv_smem, rope_smem):
    """Write one prefetched tile into the LDS buffer(s). The KV buffer is always the
    full KV_DIM-wide dequant: "fp8_dsv4_mla" gathers KV_DIM bytes too, the last 64 being
    bf16 rope read as garbage fp8 and overwritten by the slice-store below, so
    the gather stays pow-2 wide."""
    fmt = seg.fmt
    if cfg.FP8_MFMA:
        # No dequant: the scale is folded outside the loop (qk_scale on the K
        # side, the accumulator on the V side), so what lands in LDS is exactly
        # what the gather returned.
        kv_smem.store(x_u8.to(cfg.FP8_TY, bitcast=True))
        if cfg.ROPE_SEPARATE:
            rope_smem.store(k_rope.to(cfg.FP8_TY, bitcast=True))
    elif fmt.KIND == "fp8_dsv4_mla" and sc.shape[1] != x_u8.shape[1]:
        # Block-major tile from _dsv4_gather (BM): raw [BLOCK_K, 8] exponents,
        # x_u8's 8 column blocks are per-lane register repeats. Blocks 0-6 are
        # nope, block 7 is replaced by the rope, and the whole row goes to LDS
        # in one store (no rope-over-garbage WAW, no dequant of block 7).
        rl: gl.constexpr = cfg.gather_rope_l
        scw = _widen_scales(sc, rl, sc.shape[1], x_u8.shape[1])
        x0, x1 = _split2(x_u8)
        s0, s1 = _split2(scw)
        x00, x01 = _split2(x0)
        s00, s01 = _split2(s0)
        x10, x11 = _split2(x1)
        s10, s11 = _split2(s1)
        y0, y1 = _split2(x00)
        t0, t1 = _split2(s00)
        y2, y3 = _split2(x01)
        t2, t3 = _split2(s01)
        y4, y5 = _split2(x10)
        t4, t5 = _split2(s10)
        y6, _y7 = _split2(x11)
        t6, _t7 = _split2(s11)
        F8: gl.constexpr = gl.float8e4nv
        BF: gl.constexpr = gl.bfloat16
        row = _join8(
            gl.amd.cdna4.scaled_upcast(y0.to(F8, bitcast=True), t0, BF),
            gl.amd.cdna4.scaled_upcast(y1.to(F8, bitcast=True), t1, BF),
            gl.amd.cdna4.scaled_upcast(y2.to(F8, bitcast=True), t2, BF),
            gl.amd.cdna4.scaled_upcast(y3.to(F8, bitcast=True), t3, BF),
            gl.amd.cdna4.scaled_upcast(y4.to(F8, bitcast=True), t4, BF),
            gl.amd.cdna4.scaled_upcast(y5.to(F8, bitcast=True), t5, BF),
            gl.amd.cdna4.scaled_upcast(y6.to(F8, bitcast=True), t6, BF),
            k_rope,
            rl,
        )
        kv_smem.store(row)
    else:
        _deq_store_tile(x_u8, sc, kv_smem, cfg, fmt)
        if fmt.KIND == "fp8_dsv4_mla":
            kv_smem.slice(fmt.NOPE_DIM, cfg.ROPE_DIM, dim=1).store(k_rope)
        elif fmt.KIND == "fp8_dsv32_mla":
            rope_smem.store(k_rope)
        elif fmt.KIND == "fp8_scalar" and cfg.ROPE_SEPARATE:
            rope_smem.store(_fp8_to_bf16(k_rope, cfg.FP8_TY))
        # "fp8_g64": the whole head is one fp8 tile; nothing else to store.


@gluon.jit
def _qkpv(
    cfg,
    seg,
    x_u8,
    sc,
    k_rope,
    valid,
    q_dot,
    q_rope_dot,
    m_i,
    l_i,
    acc,
    head_mask,
    qk_scale,
    v_scale,
    kv_smem,
    rope_smem,
    k_start=0,
    seg_hi=0,
):
    """Stage a prefetched fp8 tile into LDS, then QK -> softmax -> PV."""
    _stage(cfg, seg, x_u8, sc, k_rope, kv_smem, rope_smem)
    return _qkpv_lds(
        cfg,
        seg,
        valid,
        q_dot,
        q_rope_dot,
        m_i,
        l_i,
        acc,
        head_mask,
        qk_scale,
        v_scale,
        kv_smem,
        rope_smem,
        k_start,
        seg_hi,
    )


@gluon.jit
def _qkpv_lds(
    cfg,
    seg,
    valid,
    q_dot,
    q_rope_dot,
    m_i,
    l_i,
    acc,
    head_mask,
    qk_scale,
    v_scale,
    kv_smem,
    rope_smem,
    k_start=0,
    seg_hi=0,
    red_smem=None,
    FIRST: gl.constexpr = 0,
):
    """QK -> softmax -> PV over a tile already resident in LDS. red_smem, if
    given, holds the row max / sum exchanges; otherwise gl.reduce is used.
    FIRST (lazy DSV4 path only): 0 tests k_start == 0 at run time, 1 compiles
    only the exact step (a segment's peeled first tile), 2 only the lazy one."""
    neg_inf = float("-inf")
    S = _qk_scores(cfg, q_dot, q_rope_dot, kv_smem, rope_smem)
    # UNI_TILE folds the tile's range test into the score mask, which is what
    # makes the partial last tile correct without a peeled masked body.
    COL_MASK: gl.constexpr = cfg.HAS_INVALID or cfg.UNI_TILE
    NEED_MASK: gl.constexpr = COL_MASK or (not cfg.HEAD_ALIGNED)
    if NEED_MASK:
        if COL_MASK:
            if cfg.UNI_TILE and not cfg.HAS_INVALID:
                # Build the range mask directly in the MFMA layout; converting
                # the slot-layout valid vector costs a cross-lane convert per
                # tile.
                col_mask = (
                    k_start
                    + gl.arange(0, cfg.BLOCK_K, layout=gl.SliceLayout(0, cfg.qk_layout))
                    < seg_hi
                )[None, :]
            else:
                col_mask = gl.convert_layout(valid, gl.SliceLayout(0, cfg.qk_layout))[
                    None, :
                ]
            if not cfg.HEAD_ALIGNED:
                col_mask = (
                    gl.convert_layout(head_mask, gl.SliceLayout(1, cfg.qk_layout))[
                        :, None
                    ]
                    & col_mask
                )
        else:
            col_mask = gl.convert_layout(head_mask, gl.SliceLayout(1, cfg.qk_layout))[
                :, None
            ]
        S = gl.where(col_mask, S, neg_inf)
    # DSV4 64-head programs: explicit P buffer so P and the row-sum partials
    # share one barrier, and a lazy softmax (stale reference max) on every tile
    # past a segment's first.
    LAZY: gl.constexpr = (
        (red_smem is not None)
        and cfg.BLOCK_M == 64
        and (not cfg.FP8_MFMA)
        and (not cfg.ASYNC_LDS)
        and seg.fmt.KIND == "fp8_dsv4_mla"
    )
    if LAZY:
        BM: gl.constexpr = cfg.BLOCK_M
        red_max = red_smem.slice(0, BM)
        red_sum = gl.allocate_shared_memory(
            gl.float32,
            [BM, cfg.N_WARPS],
            gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0]),
        )
        p_smem = gl.allocate_shared_memory(
            gl.bfloat16,
            [BM, cfg.BLOCK_K],
            gl.PaddedSharedLayout.with_identity_for(
                [[cfg.BLOCK_K, 8]], [BM, cfg.BLOCK_K], [1, 0]
            ),
        )
        if FIRST == 1:
            # Peeled first tile of a segment: exact step only. The peeled walk
            # carries l per element (_dsv4_segment reduces it once).
            m_new, l_new, acc = _softmax_pv_shared(
                cfg, S, m_i, l_i, acc, qk_scale, kv_smem, red_max, red_sum, p_smem,
                None, True,
            )
        elif FIRST == 2:
            m_new, l_new, acc = _softmax_pv_lazy(
                cfg, S, m_i, l_i, acc, qk_scale, kv_smem, red_max, red_sum, p_smem,
                True,
            )
        else:
            if k_start == 0:
                # A segment's first tile: exact step (m_i may be -inf, or below
                # this segment's scores).
                m_new, l_new, acc = _softmax_pv_shared(
                    cfg, S, m_i, l_i, acc, qk_scale, kv_smem, red_max, red_sum, p_smem
                )
            else:
                m_new, l_new, acc = _softmax_pv_lazy(
                    cfg, S, m_i, l_i, acc, qk_scale, kv_smem, red_max, red_sum, p_smem
                )
        return m_new, l_new, acc
    else:
        # Online softmax in the base-2 exponent domain; m_i carries qk_scale
        # (= scale * log2e [* k_scale for "fp8_scalar"]). max commutes with a positive
        # scale, so scale the row max instead of every element of S; what is left,
        # S * qk_scale - m_new, lowers to one FMA, and -inf columns stay -inf.
        if red_smem is not None:
            m_block = (
                _row_reduce_lds(cfg, S, red_smem.slice(0, cfg.BLOCK_M), True) * qk_scale
            )
        else:
            m_block = _rmax(S, 1) * qk_scale
        m_new = _max2(m_i, m_block)
        m_new = gl.where(m_new > neg_inf, m_new, 0.0)
        p = gl.exp2(S * qk_scale - m_new[:, None])
        alpha = gl.exp2(m_i - m_new)
        if red_smem is not None:
            l_new = l_i * alpha + _row_reduce_lds(
                cfg, p, red_smem.slice(cfg.BLOCK_M, cfg.BLOCK_M), False
            )
        else:
            l_new = l_i * alpha + gl.sum(p, axis=1)
        if cfg.ASYNC_LDS and cfg.RELAXED_LOAD:
            v = gl.amd.cdna4.async_copy.load_shared_relaxed(kv_smem, cfg.v_layout)
        else:
            v = kv_smem.load(cfg.v_layout)
        if cfg.ASYNC_LDS:
            v = v.to(cfg.FP8_TY, bitcast=True)
        # "fp8_scalar": V was staged as raw fp8 code points; apply the per-tensor scale
        # on the small side (p) and leave l scale-free: out = sum(p*s*V)/l exactly.
        if seg.fmt.KIND == "fp8_scalar" and not cfg.FP8_MFMA:
            p = p * v_scale
        if cfg.FP8_MFMA:
            p_dot = gl.convert_layout((p * cfg.P_SCALE).to(cfg.FP8_TY), cfg.p_layout)
        else:
            p_dot = gl.convert_layout(p.to(gl.bfloat16), cfg.p_layout)
        alpha_pv = gl.convert_layout(alpha, gl.SliceLayout(1, cfg.pv_layout))
        acc = acc * alpha_pv[:, None]
        acc = gl.amd.cdna4.mfma(p_dot, v, acc)
    return m_new, l_new, acc


# ---------------------------------------------------------------------------
# Non-prefetched path: bf16 segments, and the peeled masked tail when UNI_TILE
# is off (uniform only; tensor/dsmla require UNI_TILE, dsv4 takes _dsv4_segment).
# ---------------------------------------------------------------------------


@gluon.jit
def _decode_tile(
    cfg,
    seg,
    q_dot,
    q_rope_dot,
    k_start,
    hi,
    m_i,
    l_i,
    acc,
    head_mask,
    qk_scale,
    v_scale,
    kv_smem,
    rope_smem,
    offs_full,
    offs_rope,
    k_rng_slot,
    k_rng_rope,
    MASKED: gl.constexpr,
):
    """One KV tile -> online-softmax update. MASKED=True is the peeled tail
    (fully predicated); full tiles send -1 sentinels to seg.target and mask
    scores when HAS_INVALID."""
    neg_inf = float("-inf")
    fmt = seg.fmt
    cs0 = seg.cs0
    if not fmt.USE_BUFFER_LOAD:
        cs0 = cs0.to(gl.int64)  # >2 GB cache: 64-bit gather offsets
    block_idx, pos, valid1d = _slots(
        cfg,
        seg,
        k_start + k_rng_slot,
        hi,
        seg.num_rows,
        MASKED,
    )
    block_idx_g = gl.convert_layout(block_idx, gl.SliceLayout(1, cfg.gather_l))
    pos_g = gl.convert_layout(pos, gl.SliceLayout(1, cfg.gather_l))
    if MASKED:
        valid_g = gl.convert_layout(valid1d, gl.SliceLayout(1, cfg.gather_l))

    if fmt.KIND == "fp8_g64":
        NGRP: gl.constexpr = cfg.KV_DIM // 64
        kv_row = block_idx_g * cs0 + pos_g * cfg.KV_DIM
        scl_row = block_idx_g * NGRP
        scl_col = offs_full // 64
        if MASKED:
            x_u8 = _cache_load(
                seg.cache_ptr,
                kv_row,
                offs_full,
                fmt.USE_BUFFER_LOAD,
                mask=valid_g[:, None],
                other=0,
                CACHE=cfg.GATHER_CACHE,
            )
            sc = _cache_load(
                seg.alt_ptr,
                scl_row,
                scl_col,
                fmt.USE_BUFFER_LOAD,
                mask=valid_g[:, None],
                other=0.0,
                CACHE=cfg.GATHER_CACHE,
            )
        else:
            x_u8 = _cache_load(
                seg.cache_ptr,
                kv_row,
                offs_full,
                fmt.USE_BUFFER_LOAD,
                CACHE=cfg.GATHER_CACHE,
            )
            sc = _cache_load(
                seg.alt_ptr,
                scl_row,
                scl_col,
                fmt.USE_BUFFER_LOAD,
                CACHE=cfg.GATHER_CACHE,
            )
        _deq_store_tile(x_u8, sc, kv_smem, cfg, fmt)
    else:  # "bf16" (tensor/dsmla require UNI_TILE, dsv4 takes _dsv4_segment)
        kv_row2 = block_idx_g * cs0 + pos_g * fmt.TOK_EL
        if MASKED:
            kv = _cache_load(
                seg.alt_ptr,
                kv_row2,
                offs_full,
                fmt.USE_BUFFER_LOAD,
                mask=valid_g[:, None],
                other=0.0,
                CACHE=cfg.GATHER_CACHE,
            )
        else:
            kv = _cache_load(
                seg.alt_ptr,
                kv_row2,
                offs_full,
                fmt.USE_BUFFER_LOAD,
                CACHE=cfg.GATHER_CACHE,
            )
        kv_smem.store(kv)
        if cfg.ROPE_SEPARATE:
            block_idx_gr, pos_gr, valid_gr = _slots(
                cfg,
                seg,
                k_start + k_rng_rope,
                hi,
                seg.num_rows,
                MASKED,
            )
            rope_row = block_idx_gr * cs0 + pos_gr * fmt.TOK_EL + cfg.KV_DIM
            if MASKED:
                k_rope = _cache_load(
                    seg.alt_ptr,
                    rope_row,
                    offs_rope,
                    fmt.USE_BUFFER_LOAD,
                    mask=valid_gr[:, None],
                    other=0.0,
                    CACHE=cfg.GATHER_CACHE,
                )
            else:
                k_rope = _cache_load(
                    seg.alt_ptr,
                    rope_row,
                    offs_rope,
                    fmt.USE_BUFFER_LOAD,
                    CACHE=cfg.GATHER_CACHE,
                )
            rope_smem.store(k_rope)

    S = _qk_scores(cfg, q_dot, q_rope_dot, kv_smem, rope_smem)
    COL_VALID: gl.constexpr = MASKED or cfg.HAS_INVALID
    NEED_MASK: gl.constexpr = COL_VALID or (not cfg.HEAD_ALIGNED)
    if NEED_MASK:
        if COL_VALID:
            col_mask = gl.convert_layout(valid1d, gl.SliceLayout(0, cfg.qk_layout))[
                None, :
            ]
            if not cfg.HEAD_ALIGNED:
                col_mask = (
                    gl.convert_layout(head_mask, gl.SliceLayout(1, cfg.qk_layout))[
                        :, None
                    ]
                    & col_mask
                )
        else:
            col_mask = gl.convert_layout(head_mask, gl.SliceLayout(1, cfg.qk_layout))[
                :, None
            ]
        S = gl.where(col_mask, S, neg_inf)

    # exp2 softmax with qk_scale folded in; masked cols (-inf) give exp2 = 0.
    S = S * qk_scale
    m_block = _rmax(S, 1)
    m_new = _max2(m_i, m_block)
    m_new = gl.where(m_new > neg_inf, m_new, 0.0)  # guard all-masked rows
    p = gl.exp2(S - m_new[:, None])
    alpha = gl.exp2(m_i - m_new)
    l_new = l_i * alpha + gl.sum(p, axis=1)

    v = kv_smem.load(cfg.v_layout)  # [BLOCK_K, KV_DIM]
    if seg.fmt.KIND == "fp8_scalar":
        p = p * v_scale  # per-tensor V scale on the small side (see _qkpv)
    p_dot = gl.convert_layout(p.to(gl.bfloat16), cfg.p_layout)
    alpha_pv = gl.convert_layout(alpha, gl.SliceLayout(1, cfg.pv_layout))
    acc = acc * alpha_pv[:, None]
    acc = gl.amd.cdna4.mfma(p_dot, v, acc)
    return m_new, l_new, acc


@gluon.jit
def _staged_segment(
    cfg,
    seg,
    q_dot,
    q_rope_dot,
    lo,
    hi,
    m_i,
    l_i,
    acc,
    head_mask,
    qk_scale,
    v_scale,
    kv_smem,
    rope_smem,
):
    offs_full = gl.arange(0, cfg.KV_DIM, layout=gl.SliceLayout(0, cfg.gather_l))
    offs_rope = gl.arange(0, cfg.ROPE_L, layout=gl.SliceLayout(0, cfg.gather_rope_l))
    k_rng_slot = gl.arange(0, cfg.BLOCK_K, layout=cfg.slot_l)
    k_rng_rope = gl.arange(0, cfg.BLOCK_K, layout=gl.SliceLayout(1, cfg.gather_rope_l))

    if cfg.HAS_INVALID:
        # The first valid slot of this program's range is the key invalid lanes
        # gather. A range with none adds nothing, so it is skipped.
        target = _first_valid_slot(cfg, seg, seg.seg_start * 0 - 1, lo, hi)
        if target < 0:
            hi = lo
        seg = _with_target(seg, target)

    # [lo, hi_full) are full mask-free tiles; only the peeled tail is masked.
    hi_full = lo + ((hi - lo) // cfg.BLOCK_K) * cfg.BLOCK_K

    if seg.fmt.IS_FP8:
        # UNI_TILE: the partial tile is just the last iteration (no peeled
        # masked copy of the body).
        if cfg.UNI_TILE:
            n_full = (hi - lo + cfg.BLOCK_K - 1) // cfg.BLOCK_K
        else:
            n_full = (hi_full - lo) // cfg.BLOCK_K
        if n_full > 0:
            kn, ks, kr, vld = _gather_full(
                cfg,
                seg,
                lo,
                hi,
                offs_full,
                offs_rope,
                k_rng_slot,
                k_rng_rope,
            )
            # UNPEEL: one more trip instead of the peeled stage + dots of the last
            # tile after the loop. That trip prefetches past hi, which the
            # clamped slot reads keep in range, and nothing consumes it.
            n_trips = n_full
            if cfg.UNPEEL:
                n_trips = n_full + 1
            for i in range(1, n_trips):
                kn2, ks2, kr2, vld2 = _gather_full(
                    cfg,
                    seg,
                    lo + i * cfg.BLOCK_K,
                    hi,
                    offs_full,
                    offs_rope,
                    k_rng_slot,
                    k_rng_rope,
                )
                m_i, l_i, acc = _qkpv(
                    cfg,
                    seg,
                    kn,
                    ks,
                    kr,
                    vld,
                    q_dot,
                    q_rope_dot,
                    m_i,
                    l_i,
                    acc,
                    head_mask,
                    qk_scale,
                    v_scale,
                    kv_smem,
                    rope_smem,
                    lo + (i - 1) * cfg.BLOCK_K,
                    hi,
                )
                kn, ks, kr, vld = kn2, ks2, kr2, vld2
            if not cfg.UNPEEL:
                m_i, l_i, acc = _qkpv(
                    cfg,
                    seg,
                    kn,
                    ks,
                    kr,
                    vld,
                    q_dot,
                    q_rope_dot,
                    m_i,
                    l_i,
                    acc,
                    head_mask,
                    qk_scale,
                    v_scale,
                    kv_smem,
                    rope_smem,
                    lo + (n_full - 1) * cfg.BLOCK_K,
                    hi,
                )
    else:
        for k_start in range(lo, hi_full, cfg.BLOCK_K):
            m_i, l_i, acc = _decode_tile(
                cfg,
                seg,
                q_dot,
                q_rope_dot,
                k_start,
                hi,
                m_i,
                l_i,
                acc,
                head_mask,
                qk_scale,
                v_scale,
                kv_smem,
                rope_smem,
                offs_full,
                offs_rope,
                k_rng_slot,
                k_rng_rope,
                False,
            )

    if ((not cfg.UNI_TILE) or (not seg.fmt.IS_FP8)) and hi_full < hi:
        m_i, l_i, acc = _decode_tile(
            cfg,
            seg,
            q_dot,
            q_rope_dot,
            hi_full,
            hi,
            m_i,
            l_i,
            acc,
            head_mask,
            qk_scale,
            v_scale,
            kv_smem,
            rope_smem,
            offs_full,
            offs_rope,
            k_rng_slot,
            k_rng_rope,
            True,
        )
    return m_i, l_i, acc


# The fp8_dsv4_mla walk and its helpers.


@gluon.jit
def _dsv4_slot_ids(
    cfg,
    base,
    k_start,
    seg_hi,
    k_rng_slot,
    k_rng_rope,
    k_rng_col,
    GUARD: gl.constexpr = False,
):
    """Slot ids of one tile in every layout it uses, in one round trip.

    Clamped into range like _slots; the score mask drops the duplicates.
    GUARD: the segment may be empty (seg_hi == 0); then nothing is read and
    the ids are 0 (the caller walks no tile with them)."""
    if GUARD:
        last = gl.maximum(seg_hi - 1, 0)
        o_g = gl.minimum(k_start + k_rng_slot, last)
        o_r = gl.minimum(k_start + k_rng_rope, last)
        s_g = _read_slots_at(cfg, base, o_g, o_g < seg_hi)
        s_r = _read_slots_at(cfg, base, o_r, o_r < seg_hi)
        if cfg.HAS_INVALID:
            o_c = gl.minimum(k_start + k_rng_col, last)
            s_c = _read_slots_at(cfg, base, o_c, o_c < seg_hi)
        else:
            s_c = k_rng_col  # unread
        return s_g, s_r, s_c
    last = seg_hi - 1
    s_g = _read_slots_at(cfg, base, gl.minimum(k_start + k_rng_slot, last))
    s_r = _read_slots_at(cfg, base, gl.minimum(k_start + k_rng_rope, last))
    if cfg.HAS_INVALID:
        s_c = _read_slots_at(cfg, base, gl.minimum(k_start + k_rng_col, last))
    else:
        s_c = k_rng_col  # unread
    return s_g, s_r, s_c


@gluon.jit
def _split_slot_pow2(cfg, slot, SHIFT: gl.constexpr):
    """_split_slot by shifts; slots are non-negative here."""
    if cfg.SLOT_U32:
        slot = slot.to(gl.uint32)
    blk = slot >> SHIFT
    return blk.to(gl.int32), (slot - (blk << SHIFT)).to(gl.int32)


@gluon.jit
def _dsv4_gather(
    cfg,
    seg,
    k_start,
    seg_hi,
    offs_full,
    offs_rope,
    k_rng_slot,
    k_rng_rope,
    k_rng_col,
    slots,
    MASKED_GATHER: gl.constexpr = False,
):
    """Issue one fp8_dsv4_mla tile's gathers from slot ids read a tile earlier.
    Returns (x, sc, k_rope, valid), valid in the score-column layout.
    MASKED_GATHER (buffer loads only): sentinel and past-the-end lanes load 0 via
    an out-of-range offset instead of gathering seg.target."""
    SHIFT: gl.constexpr = seg.fmt.BLOCK_SIZE.bit_length() - 1
    gl.static_assert(
        seg.fmt.BLOCK_SIZE == 1 << SHIFT, "fp8_dsv4_mla pages must be a power of two"
    )
    fmt = seg.fmt
    cache_ptr = seg.cache_ptr
    cs0 = seg.cs0
    s_g, s_r, s_c = slots
    if not fmt.USE_BUFFER_LOAD:
        cs0 = cs0.to(gl.int64)  # >2 GB cache: 64-bit gather offsets
    MG: gl.constexpr = MASKED_GATHER and cfg.HAS_INVALID
    m_g = None
    m_r = None
    if cfg.HAS_INVALID:
        v_g = (k_start + k_rng_slot < seg_hi) & (s_g >= 0)
        v_r = (k_start + k_rng_rope < seg_hi) & (s_r >= 0)
        if MG:
            # Masked lanes read 0 (nope, scale code and rope all 0, so the
            # dequantized row is 0); the score mask drops them.
            gl.static_assert(fmt.USE_BUFFER_LOAD, "MASKED_GATHER needs buffer loads")
            s_g = gl.where(v_g, s_g, 0)
            s_r = gl.where(v_r, s_r, 0)
            m_g = v_g[:, None]
            m_r = v_r[:, None]
        else:
            # as in _slots: sentinels gather the target, the score mask drops them
            s_g = gl.where(v_g, s_g, seg.target)
            s_r = gl.where(v_r, s_r, seg.target)
        valid = (k_start + k_rng_col < seg_hi) & (s_c >= 0)
    else:
        valid = k_start + k_rng_col < seg_hi
    # carried as i32: a loop-carried i1 vector is repacked every iteration
    valid = valid.to(gl.int32)
    bgr, pgr = _split_slot_pow2(cfg, s_r, SHIFT)
    # Block-major tile (DSV4_BIG): see _stage. Rows, mask and offsets all come
    # from the rope slot ids, already in gather_rope_l's row slice.
    BM: gl.constexpr = (
        MG
        and fmt.DEQ == "upcast"
        and not cfg.FP8_MFMA
        and cfg.KV_DIM == 512
        and cfg.ROPE_DIM == 64
        and fmt.NOPE_DIM == 448
        and cfg.BLOCK_K == 64
        and cfg.NUM_WARPS == 8
        and fmt.SCL_TRAILER_U8 == 8
    )
    if BM:
        rl: gl.constexpr = cfg.gather_rope_l
        row_r = bgr * cs0 + pgr * fmt.TOK_U8
        scl_r = bgr * cs0 + (fmt.TOK_U8 << SHIFT) + pgr * fmt.SCL_TRAILER_U8
        # Raw [BLOCK_K, 8] exponent bytes, one 8 B load per lane (byte 7 is the
        # trailer's pad); _stage widens them in registers.
        sc3_l: gl.constexpr = gl.BlockedLayout(
            [1, 8, 8], [8, 1, 8], [cfg.NUM_WARPS, 1, 1], [2, 1, 0]
        )
        sc_l: gl.constexpr = gl.SliceLayout(2, sc3_l)
        sc_rows: gl.constexpr = gl.SliceLayout(1, sc_l)
        sc = _cache_load(
            cache_ptr,
            gl.convert_layout(scl_r, sc_rows, assert_trivial=True),
            gl.arange(0, 8, layout=gl.SliceLayout(0, sc_l)),
            True,
            mask=gl.convert_layout(v_r, sc_rows, assert_trivial=True)[:, None],
            CACHE=cfg.GATHER_CACHE,
        )
        # One load of the whole row in rl: each 64-column block is a register
        # repeat, so _stage's block splits are renames. Block 7 (the rope's
        # first bytes) is never consumed, so LLVM drops its loads (unless
        # PREFETCH carries the tile across iterations).
        x_u8 = _cache_load(
            cache_ptr,
            row_r,
            gl.arange(0, cfg.KV_DIM, layout=gl.SliceLayout(0, rl)),
            True,
            mask=m_r,
            CACHE=cfg.GATHER_CACHE,
        )
        k_rope = _cache_load(
            seg.alt_ptr,
            bgr * (cs0 // 2) + pgr * fmt.TOK_U16 + fmt.ROPE_U16_OFF,
            offs_rope,
            fmt.USE_BUFFER_LOAD,
            mask=m_r,
            CACHE=cfg.GATHER_CACHE,
        )
    else:
        bg, pg = _split_slot_pow2(cfg, s_g, SHIFT)
        nope_row = bg * cs0 + pg * fmt.TOK_U8
        scl_row = bg * cs0 + (fmt.TOK_U8 << SHIFT) + pg * fmt.SCL_TRAILER_U8
        # Scales first (vmcnt counts in order), as the dwords holding each exponent
        # byte (_dsv4_scales extracts it; carried i8 would be repacked).
        if fmt.NARROW_SCALE and not fmt.USE_BUFFER_LOAD and cfg.SCL_DWORD:
            cols = gl.arange(0, fmt.NG, layout=gl.SliceLayout(0, fmt.scl_l))
            rows = gl.convert_layout(scl_row, gl.SliceLayout(1, fmt.scl_l))
            p32 = cache_ptr.to(gl.pointer_type(gl.int32), bitcast=True)
            sc = gl.load(
                p32 + ((rows[:, None] + (cols & -4)[None, :]) >> 2),
                cache_modifier=cfg.GATHER_CACHE,
            )
        elif fmt.NARROW_SCALE and not fmt.USE_BUFFER_LOAD:
            # pitch not 4-aligned: byte loads
            sc = _scale_load(
                cache_ptr,
                scl_row,
                scl_row,
                fmt.USE_BUFFER_LOAD,
                cfg.gather_l,
                fmt.scl_l,
                fmt.NG,
                cfg.KV_DIM,
                False,
                127,
                CACHE=cfg.GATHER_CACHE,
                RAW=True,
            )
        else:
            sc = _cache_load(
                cache_ptr,
                scl_row,
                offs_full // 64,
                fmt.USE_BUFFER_LOAD,
                mask=m_g,
                CACHE=cfg.GATHER_CACHE,
            )
        if fmt.DEQ == "asm":
            # _scaled_upcast_asm reads the same bytes as int16 (4 packed fp8 per VGPR).
            offs_full16 = gl.arange(
                0, cfg.KV_DIM // 2, layout=gl.SliceLayout(0, cfg.gather16_l)
            )
            x_u8 = _cache_load(
                seg.alt_ptr,
                gl.convert_layout(nope_row >> 1, gl.SliceLayout(1, cfg.gather16_l)),
                offs_full16,
                fmt.USE_BUFFER_LOAD,
                CACHE=cfg.GATHER_CACHE,
            )
        else:
            x_u8 = _cache_load(
                cache_ptr,
                nope_row,
                offs_full,
                fmt.USE_BUFFER_LOAD,
                mask=m_g,
                CACHE=cfg.GATHER_CACHE,
            )
        k_rope = _cache_load(
            seg.alt_ptr,
            bgr * (cs0 // 2) + pgr * fmt.TOK_U16 + fmt.ROPE_U16_OFF,
            offs_rope,
            fmt.USE_BUFFER_LOAD,
            mask=m_r,
            CACHE=cfg.GATHER_CACHE,
        )
    return x_u8, sc, k_rope, valid


@gluon.jit
def _dsv4_scales(cfg, seg, sc):
    """A _dsv4_gather tile's exponents as u8 in gather_l: [BLOCK_K, NG] dwords or
    bytes are unpacked and widened; the buffer-load gather is already wide."""
    fmt = seg.fmt
    if fmt.NARROW_SCALE and not fmt.USE_BUFFER_LOAD:
        if cfg.SCL_DWORD:
            cols = gl.arange(0, fmt.NG, layout=gl.SliceLayout(0, fmt.scl_l))
            sc = ((sc >> ((cols & 3) * 8)[None, :]) & 0xFF).to(gl.uint8)
        sc = _widen_scales(sc, cfg.gather_l, fmt.NG, cfg.KV_DIM)
    return sc


@gluon.jit
def _dsv4_tile_step(
    cfg,
    seg,
    base,
    k_t,
    hi,
    offs_full,
    offs_rope,
    k_rng_slot,
    k_rng_rope,
    k_rng_col,
    ids,
    MG: gl.constexpr,
    q_dot,
    q_rope_dot,
    m_i,
    l_i,
    acc,
    head_mask,
    qk_scale,
    v_scale,
    kv_smem,
    rope_smem,
    red_smem,
    FIRST: gl.constexpr,
):
    """One non-prefetched _dsv4_segment tile: gather, stage, read the next
    tile's slot ids, then QK/softmax/PV. Returns the next ids and the state."""
    BK: gl.constexpr = cfg.BLOCK_K
    tile = _dsv4_gather(
        cfg,
        seg,
        k_t,
        hi,
        offs_full,
        offs_rope,
        k_rng_slot,
        k_rng_rope,
        k_rng_col,
        ids,
        MG,
    )
    _stage(
        cfg,
        seg,
        tile[0],
        _dsv4_scales(cfg, seg, tile[1]),
        tile[2],
        kv_smem,
        rope_smem,
    )
    valid = tile[3] != 0
    ids = _dsv4_slot_ids(cfg, base, k_t + BK, hi, k_rng_slot, k_rng_rope, k_rng_col)
    m_i, l_i, acc = _qkpv_lds(
        cfg,
        seg,
        valid,
        q_dot,
        q_rope_dot,
        m_i,
        l_i,
        acc,
        head_mask,
        qk_scale,
        v_scale,
        kv_smem,
        rope_smem,
        k_t,
        hi,
        red_smem,
        FIRST,
    )
    return ids, m_i, l_i, acc


@gluon.jit
def _dsv4_segment(
    cfg,
    seg,
    q_dot,
    q_rope_dot,
    lo,
    hi,
    m_i,
    l_i,
    acc,
    head_mask,
    qk_scale,
    v_scale,
    kv_smem,
    rope_smem,
    red_smem=None,
    PREFETCH: gl.constexpr = False,
    MASKED: gl.constexpr = False,
    ids0=None,
    LAZY_FIRST: gl.constexpr = False,
    L2D_IN: gl.constexpr = False,
    L2D_OUT: gl.constexpr = False,
):
    """The fp8_dsv4_mla walk (UNI_TILE). ids0, if given, are tile lo's slot ids
    already read (the kernel issues them in the Q load's shadow). A tile's slot ids are read a tile ahead
    of its gathers; PREFETCH also issues the gathers a tile ahead, after staging
    the current tile, so the in-flight tile needs no back-edge copy."""
    BK: gl.constexpr = cfg.BLOCK_K
    offs_full = gl.arange(0, cfg.KV_DIM, layout=gl.SliceLayout(0, cfg.gather_l))
    offs_rope = gl.arange(0, cfg.ROPE_L, layout=gl.SliceLayout(0, cfg.gather_rope_l))
    k_rng_slot = gl.arange(0, BK, layout=cfg.slot_l)
    k_rng_rope = gl.arange(0, BK, layout=gl.SliceLayout(1, cfg.gather_rope_l))
    k_rng_col = gl.arange(0, BK, layout=gl.SliceLayout(0, cfg.qk_layout))
    # Masked gathers need no sentinel target, so the cross-warp search for one
    # (and its barrier) goes; an all-sentinel segment then walks with P = 0.
    MG: gl.constexpr = (
        MASKED and cfg.HAS_INVALID and seg.fmt.USE_BUFFER_LOAD and seg.fmt.DEQ != "asm"
    )
    # Lazy-softmax programs peel each segment's exact first tile out of the
    # loop, so acc has a single PV producer per loop iteration (same
    # predicate as _qkpv_lds's LAZY).
    PEEL: gl.constexpr = (
        (not PREFETCH)
        and (red_smem is not None)
        and cfg.BLOCK_M == 64
        and (not cfg.FP8_MFMA)
        and (not cfg.ASYNC_LDS)
        and seg.fmt.KIND == "fp8_dsv4_mla"
    )
    gl.static_assert(PEEL or not (L2D_IN or L2D_OUT), "per-element l needs PEEL")
    if PEEL and not L2D_IN:
        # Row sums ride per element through the peeled walk: the incoming l_i
        # sits in column 0, and one cross-warp reduction (here, or after the
        # next segment when L2D_OUT) replaces a row-sum exchange per tile.
        col0 = gl.arange(0, BK, layout=gl.SliceLayout(0, cfg.qk_layout)) == 0
        l_i = gl.where(col0[None, :], l_i[:, None], 0.0)
    n = (hi - lo + BK - 1) // BK
    if n > 0:
        base = seg.indices_ptr + seg.seg_start
        if ids0 is None:
            ids = _dsv4_slot_ids(cfg, base, lo, hi, k_rng_slot, k_rng_rope, k_rng_col)
        else:
            ids = ids0
        if PREFETCH:
            ids1 = _dsv4_slot_ids(
                cfg, base, lo + BK, hi, k_rng_slot, k_rng_rope, k_rng_col
            )
        if cfg.HAS_INVALID and not MG:
            # Sentinels gather the first tile's largest slot id; only an all-sentinel
            # first tile searches further.
            target = _first_valid_slot(cfg, seg, gl.max(ids[0], axis=0), lo + BK, hi)
            n = gl.where(target < 0, 0, n)
            seg = _with_target(seg, target)
        if PEEL:
            if n > 0:
                ids, m_i, l_i, acc = _dsv4_tile_step(
                    cfg, seg, base, lo, hi, offs_full, offs_rope, k_rng_slot,
                    k_rng_rope, k_rng_col, ids, MG, q_dot, q_rope_dot, m_i, l_i,
                    acc, head_mask, qk_scale, v_scale, kv_smem, rope_smem,
                    red_smem, 2 if LAZY_FIRST else 1,
                )
                for t in range(1, n):
                    ids, m_i, l_i, acc = _dsv4_tile_step(
                        cfg, seg, base, lo + t * BK, hi, offs_full, offs_rope,
                        k_rng_slot, k_rng_rope, k_rng_col, ids, MG, q_dot,
                        q_rope_dot, m_i, l_i, acc, head_mask, qk_scale, v_scale,
                        kv_smem, rope_smem, red_smem, 2,
                    )
        elif n > 0:
            if PREFETCH:
                tile = _dsv4_gather(
                    cfg,
                    seg,
                    lo,
                    hi,
                    offs_full,
                    offs_rope,
                    k_rng_slot,
                    k_rng_rope,
                    k_rng_col,
                    ids,
                    MG,
                )
                ids = ids1
            for t in range(n):
                k_t = lo + t * BK
                if not PREFETCH:
                    tile = _dsv4_gather(
                        cfg,
                        seg,
                        k_t,
                        hi,
                        offs_full,
                        offs_rope,
                        k_rng_slot,
                        k_rng_rope,
                        k_rng_col,
                        ids,
                        MG,
                    )
                _stage(
                    cfg,
                    seg,
                    tile[0],
                    _dsv4_scales(cfg, seg, tile[1]),
                    tile[2],
                    kv_smem,
                    rope_smem,
                )
                valid = tile[3] != 0
                # In flight during this tile's dots; past the range the ids clamp to
                # the last one.
                if PREFETCH:
                    tile = _dsv4_gather(
                        cfg,
                        seg,
                        k_t + BK,
                        hi,
                        offs_full,
                        offs_rope,
                        k_rng_slot,
                        k_rng_rope,
                        k_rng_col,
                        ids,
                        MG,
                    )
                    ids = _dsv4_slot_ids(
                        cfg, base, k_t + 2 * BK, hi, k_rng_slot, k_rng_rope, k_rng_col
                    )
                else:
                    ids = _dsv4_slot_ids(
                        cfg, base, k_t + BK, hi, k_rng_slot, k_rng_rope, k_rng_col
                    )
                m_i, l_i, acc = _qkpv_lds(
                    cfg,
                    seg,
                    valid,
                    q_dot,
                    q_rope_dot,
                    m_i,
                    l_i,
                    acc,
                    head_mask,
                    qk_scale,
                    v_scale,
                    kv_smem,
                    rope_smem,
                    k_t,
                    hi,
                    red_smem,
                )
    if PEEL and not L2D_OUT:
        l_i = _row_reduce_lds(cfg, l_i, red_smem.slice(0, cfg.BLOCK_M), False)
    return m_i, l_i, acc


@gluon.jit
def _segment(
    cfg,
    seg,
    q_dot,
    q_rope_dot,
    lo,
    hi,
    m_i,
    l_i,
    acc,
    head_mask,
    qk_scale,
    v_scale,
    kv_smem,
    rope_smem,
    red_smem,
    DSV4_PREFETCH: gl.constexpr,
    DSV4_MASKED: gl.constexpr = False,
    ids0=None,
    LAZY_FIRST: gl.constexpr = False,
    L2D_IN: gl.constexpr = False,
    L2D_OUT: gl.constexpr = False,
):
    """Walk keys [lo, hi) of one segment with its format's walk. LAZY_FIRST:
    m_i already holds an earlier segment's max, so the peeled dsv4 walk takes
    its first tile lazily too (overflow, incl. m_i = -inf, redoes it exactly).
    L2D_IN / L2D_OUT: l_i arrives / leaves as the peeled dsv4 walk's
    per-element [BM, BK] partial (consecutive dsv4 segments share one
    reduction)."""
    if seg.fmt.KIND == "fp8_dsv4_mla":
        m_i, l_i, acc = _dsv4_segment(
            cfg,
            seg,
            q_dot,
            q_rope_dot,
            lo,
            hi,
            m_i,
            l_i,
            acc,
            head_mask,
            qk_scale,
            v_scale,
            kv_smem,
            rope_smem,
            red_smem,
            DSV4_PREFETCH,
            DSV4_MASKED,
            ids0,
            LAZY_FIRST,
            L2D_IN,
            L2D_OUT,
        )
    elif cfg.ASYNC_LDS:
        m_i, l_i, acc = _async_segment(
            cfg,
            seg,
            q_dot,
            q_rope_dot,
            lo,
            hi,
            m_i,
            l_i,
            acc,
            head_mask,
            qk_scale,
            v_scale,
            kv_smem,
            rope_smem,
        )
    else:
        m_i, l_i, acc = _staged_segment(
            cfg,
            seg,
            q_dot,
            q_rope_dot,
            lo,
            hi,
            m_i,
            l_i,
            acc,
            head_mask,
            qk_scale,
            v_scale,
            kv_smem,
            rope_smem,
        )
    return m_i, l_i, acc


@gluon.jit
def _inv_rope(x, cs_row, ROPE_DIM: gl.constexpr):
    """Inverse GPT-J RoPE on the trailing ROPE_DIM lanes of x [M, D] f32, with
    the row's cos | sin at cs_row: even * cos + odd * sin, odd * cos - even * sin.
    NoPE pairs take cos 1 and sin 0, so one expression covers the row."""
    M: gl.constexpr = x.shape[0]
    D: gl.constexpr = x.shape[1]
    even, odd = gl.split(gl.reshape(x, [M, D // 2, 2]))
    k = gl.arange(0, D // 2, layout=gl.SliceLayout(0, even.type.layout))
    k = k - (D - ROPE_DIM) // 2
    # buffer_load folds the mask into the offset; a masked gl.load branches on exec.
    cos = gl.amd.cdna4.buffer_load(ptr=cs_row, offsets=k, mask=k >= 0, other=1.0)
    sin = gl.amd.cdna4.buffer_load(
        ptr=cs_row + ROPE_DIM // 2, offsets=k, mask=k >= 0, other=0.0
    )
    cos, sin = cos[None, :], sin[None, :]
    rot = gl.join(gl.fma(even, cos, odd * sin), gl.fma(odd, cos, -(even * sin)))
    return gl.reshape(rot, [M, D])


@gluon.jit
def _inv_rope_smem(x, cs_smem):
    """_inv_rope with the row's cos | sin already expanded to D // 2 pairs each
    (NoPE pairs 1 and 0) in cs_smem [D]: a broadcast LDS read instead of a
    global load at the end of the token."""
    M: gl.constexpr = x.shape[0]
    D: gl.constexpr = x.shape[1]
    even, odd = gl.split(gl.reshape(x, [M, D // 2, 2]))
    k_l: gl.constexpr = gl.SliceLayout(0, even.type.layout)
    cos = cs_smem.slice(0, D // 2).load(k_l).to(gl.float32)[None, :]
    sin = cs_smem.slice(D // 2, D // 2).load(k_l).to(gl.float32)[None, :]
    rot = gl.join(gl.fma(even, cos, odd * sin), gl.fma(odd, cos, -(even * sin)))
    return gl.reshape(rot, [M, D])


@gluon.jit
def _epilogue_store_pre(
    x,
    out_ptr,
    out_stride0,
    out_stride1,
    row,
    num_heads,
    work_l: gl.constexpr,
    cs_row,
    scale_ptr,
    scale_stride0,
    INV_ROPE: gl.constexpr,
    OUT_MXFP8: gl.constexpr,
    ROPE_DIM: gl.constexpr,
    STORE_CACHE: gl.constexpr = "",
    cs_vals=None,
    cs_smem=None,
):
    """_epilogue_store for the persistent walk: the row's cos | sin pointer
    comes in resolved (its position was loaded tokens ahead). With cs_smem,
    cos | sin arrive as cs_vals (loaded at the token's start, one per lane) and
    go through cs_smem; the move into work_l's barrier orders the read."""
    M: gl.constexpr = x.shape[0]
    D: gl.constexpr = x.shape[1]
    if INV_ROPE and cs_smem is not None:
        cs_smem.store(cs_vals)
    x = gl.convert_layout(x.to(gl.bfloat16), work_l).to(gl.float32)
    if INV_ROPE:
        if cs_smem is not None:
            x = _inv_rope_smem(x, cs_smem)
        else:
            x = _inv_rope(x, cs_row, ROPE_DIM)
    if OUT_MXFP8:
        x = _mxfp8(
            x, scale_ptr + row.to(gl.int64) * scale_stride0, 0, num_heads, STORE_CACHE
        )
    hs = gl.arange(0, M, layout=gl.SliceLayout(1, x.type.layout))
    ds = gl.arange(0, D, layout=gl.SliceLayout(0, x.type.layout))
    row_ptr = out_ptr + row.to(gl.int64) * out_stride0
    gl.amd.cdna4.buffer_store(
        x.to(out_ptr.dtype.element_ty),
        ptr=row_ptr,
        offsets=(hs[:, None] * out_stride1 + ds[None, :]).to(gl.int32),
        mask=(hs < num_heads)[:, None],
        cache=STORE_CACHE,
    )


@gluon.jit
def _mxfp8(x, scale_ptr, h0, num_heads, STORE_CACHE: gl.constexpr = ""):
    """MXFP8 of x [M, D] f32, heads h0 onwards of one row: one E8M0 byte per 32
    lanes, stored to scale_ptr [H, D // 32]. Returns the values to store as e4m3."""
    M: gl.constexpr = x.shape[0]
    D: gl.constexpr = x.shape[1]
    blocks = gl.reshape(x, [M, D // 32, 32])
    amax = gl.maximum(gl.max(gl.abs(blocks), axis=2), 1.1754943508222875e-38)
    bits = gl.ceil(gl.log2(amax / 448.0)) + 127.0
    bits = gl.minimum(gl.maximum(bits, 0.0), 254.0)
    scl_l: gl.constexpr = bits.type.layout
    hs = h0 + gl.arange(0, M, layout=gl.SliceLayout(1, scl_l))
    gs = gl.arange(0, D // 32, layout=gl.SliceLayout(0, scl_l))
    gl.amd.cdna4.buffer_store(
        bits.to(gl.uint8),
        ptr=scale_ptr,
        offsets=(hs[:, None] * (D // 32) + gs[None, :]).to(gl.int32),
        mask=(hs < num_heads)[:, None],
        cache=STORE_CACHE,
    )
    # The reciprocal, since a divisor of 2^-127 would flush to zero.
    return gl.reshape(blocks * gl.exp2(127.0 - bits)[:, :, None], [M, D])


@gluon.jit
def _epilogue_store(
    x,
    out_ptr,
    out_stride0,
    out_stride1,
    row,
    h0,
    num_heads,
    work_l: gl.constexpr,
    pos_ptr,
    cs_ptr,
    cs_stride,
    scale_ptr,
    scale_stride0,
    ROPE_DIM: gl.constexpr,
    INV_ROPE: gl.constexpr,
    OUT_MXFP8: gl.constexpr,
    STORE_CACHE: gl.constexpr = "",
):
    """Store x [M, D] (one query row, heads h0 onwards) as vLLM's pre-wo_a passes
    would: inverse RoPE (INV_ROPE), then e4m3 with an E8M0 byte per 32 lanes
    (OUT_MXFP8). Rows are rounded to bf16 first, as the unfused path stores them."""
    M: gl.constexpr = x.shape[0]
    D: gl.constexpr = x.shape[1]
    if INV_ROPE:
        # Read the position before the move into work_l to hide its latency.
        cs_row = cs_ptr + gl.load(pos_ptr + row).to(gl.int64) * cs_stride
    x = gl.convert_layout(x.to(gl.bfloat16), work_l).to(gl.float32)
    if INV_ROPE:
        x = _inv_rope(x, cs_row, ROPE_DIM)
    if OUT_MXFP8:
        x = _mxfp8(
            x, scale_ptr + row.to(gl.int64) * scale_stride0, h0, num_heads, STORE_CACHE
        )
    hs = h0 + gl.arange(0, M, layout=gl.SliceLayout(1, x.type.layout))
    ds = gl.arange(0, D, layout=gl.SliceLayout(0, x.type.layout))
    row_ptr = out_ptr + row.to(gl.int64) * out_stride0  # 32-bit offset would overflow
    gl.amd.cdna4.buffer_store(
        x.to(out_ptr.dtype.element_ty),
        ptr=row_ptr,
        offsets=(hs[:, None] * out_stride1 + ds[None, :]).to(gl.int32),
        mask=(hs < num_heads)[:, None],
        cache=STORE_CACHE,
    )


@gluon.jit
def _xcd_work(GRID_ORDER: gl.constexpr, NUM_XCDS: gl.constexpr, SPLIT_K: gl.constexpr):
    """(query, split, head block) of this program, remapped with remap_xcd so
    the programs that read the same KV rows share an XCD and its L2."""
    n0 = gl.num_programs(0)
    n1 = gl.num_programs(1)
    n2 = gl.num_programs(2)
    lid = gl.program_id(0) + n0 * (gl.program_id(1) + n1 * gl.program_id(2))
    w = remap_xcd(lid, n0 * n1 * n2, NUM_XCDS)
    nh = gl.num_programs(GRID_ORDER.index("h"))
    ns = gl.num_programs(GRID_ORDER.index("s"))
    if SPLIT_K:
        # Rows in blocks of ceil(nq / NUM_XCDS), about one per XCD; split-major
        # inside a block, head block fastest.
        nq = gl.num_programs(GRID_ORDER.index("q"))
        t = (nq + NUM_XCDS - 1) // NUM_XCDS
        per = t * ns * nh
        blk = w // per
        i = w % per
        rows = gl.minimum(t, nq - blk * t)
        r = i % (rows * nh)
        q, s, h = blk * t + r // nh, i // (rows * nh), r % nh
    else:
        # One split per row: row-major is the same order.
        q, s, h = w // (nh * ns), (w // nh) % ns, w % nh
    return q, s, h


_sparse_mla_repr = make_kernel_repr(
    "_sparse_mla",
    [
        "BLOCK_M",
        "BLOCK_K",
        "HEAD_SIZE",
        "SPLIT_K",
        "MAIN_FMT",
        "ROPE_SEPARATE",
        "FP8_MFMA",
        "FP8_FNUZ",
    ],
)


# Split counts follow the batch, so they (and the stride they scale) stay out of the
# compile key, as does the alignment of positions, which callers slice at any offset.
@gluon.jit(
    repr=_sparse_mla_repr,
    do_not_specialize=["pm_stride0", "num_splits", "main_num_splits"],
    do_not_specialize_on_alignment=["pos_ptr"],
)
def _sparse_mla(
    # Shapes below: C = queries, H = num_heads, S = HEAD_SIZE (the V width),
    # R = ROPE_DIM, nnz = total gathered tokens in a segment's index list.
    q_ptr,  # [C, H, S (+R when ROPE_SEPARATE)] bf16
    # One segment = a cache plus its index list. The cache is paged
    # [num_blocks, BLOCK_SIZE, row] (BLOCK_SIZE = 1 for a flat pool), and
    # indices[indptr[t]:indptr[t + 1]] are the rows query t attends to. The two
    # cache pointers are the same allocation under different element types;
    # which of them is live depends on the format (see Seg).
    main_cache_ptr,  # main (SWA) cache, u8 view
    main_cache_bf16_ptr,  # bf16 view of it, or the f32 scale pool ("fp8_g64")
    main_indices_ptr,  # [nnz_main] int32 row ids
    main_indptr_ptr,  # [C + 1] int32
    extra_cache_ptr,  # top-k segment; aliases main when HAS_EXTRA=False
    extra_cache_bf16_ptr,
    extra_indices_ptr,  # [nnz_extra] int32
    extra_indptr_ptr,  # [C + 1] int32
    attn_sink_ptr,  # [H] f32, HAS_SINK only
    out_ptr,  # [C, H, S] bf16, written without SPLIT_K
    # Split-K partials, one slot per launched split program (P >= num_splits),
    # written instead of out_ptr with SPLIT_K (unused placeholders otherwise).
    part_m_ptr,  # [C, P, H] f32 row max, base-2 domain
    part_l_ptr,  # [C, P, H] f32 row sum
    part_acc_ptr,  # [C, P, H, S] bf16 or f32, un-normalized
    # f32 side-channel per segment: scalar k_scale ("fp8_scalar") or f32 cache view
    # ("fp8_dsv32_mla"). None elides the argument, keeping other formats' kernarg
    # layouts unchanged.
    main_scl_ptr,
    extra_scl_ptr,
    scale: gl.constexpr,
    q_stride0: gl.constexpr,
    q_stride1: gl.constexpr,
    out_stride0: gl.constexpr,
    out_stride1: gl.constexpr,
    main_cs0,
    extra_cs0,
    main_num_rows,
    extra_num_rows,
    pm_stride0,
    pm_stride_s: gl.constexpr,
    pa_stride0,
    pa_stride_s: gl.constexpr,
    pa_stride_h: gl.constexpr,
    num_heads: gl.constexpr,
    HAS_EXTRA: gl.constexpr,
    HAS_SINK: gl.constexpr,
    MAIN_FMT: gl.constexpr,
    EXTRA_FMT: gl.constexpr,
    MAIN_BLOCK_SIZE: gl.constexpr,
    EXTRA_BLOCK_SIZE: gl.constexpr,
    CS0_ALIGN: gl.constexpr,
    NOPE_DIM: gl.constexpr,
    ROPE_DIM: gl.constexpr,
    HEAD_SIZE: gl.constexpr,
    ROPE_SEPARATE: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_K: gl.constexpr,
    num_splits,
    SPLIT_K: gl.constexpr,
    HEAD_ALIGNED: gl.constexpr,
    # NOPE_CHUNK: extent of one dequant piece along CHUNK_AXIS (0 = rows,
    # 1 = columns); >= the tile's extent means one shot.
    NOPE_CHUNK: gl.constexpr,
    CHUNK_AXIS: gl.constexpr,
    PART_STORE_CACHE: gl.constexpr,
    UNI_TILE: gl.constexpr,
    GRID_ORDER: gl.constexpr,
    Q_CACHE: gl.constexpr,
    # main_num_splits <= num_splits: splitting the SWA window past its tile count
    # only manufactures masked partial tiles, so main stops early and extra
    # keeps all programs (surplus ones get an empty main range).
    main_num_splits,
    # ADAPTIVE_SPLITS: re-decide the useful split count per query at runtime.
    ADAPTIVE_SPLITS: gl.constexpr,
    DEQ: gl.constexpr,  # see Fmt.DEQ
    # Per-cache buffer/global gate: buffer_load carries a 32-bit offset (2 GB),
    # and the two caches are sized independently.
    MAIN_USE_BUFFER_LOAD: gl.constexpr,
    EXTRA_USE_BUFFER_LOAD: gl.constexpr,
    IDX_BUFFER_LOAD: gl.constexpr,
    HAS_INVALID: gl.constexpr,
    FP8_MFMA: gl.constexpr = False,
    # fp8 is e4m3fnuz (gfx942) rather than OCP e4m3: the cache, the q this kernel
    # quantizes, and the fp8 dot operands.
    FP8_FNUZ: gl.constexpr = False,
    # q already quantized to e4m3 by the caller, plus the scalar f32 scale it
    # was quantized with. This is the calling convention aiter's asm
    # mla_decode_fwd uses, where vLLM passes layer._q_scale.
    q_scl_ptr=None,
    Q_FP8: gl.constexpr = False,
    # [C, H] f32 natural-log LSE, written only when HAS_LSE.
    lse_ptr=None,
    HAS_LSE: gl.constexpr = False,
    # Defaults keep every existing launch byte-identical; the MLA launcher opts in.
    GATHER_CACHE: gl.constexpr = _CG,
    IDX_CACHE: gl.constexpr = _NO_CACHE,
    ASYNC_LDS: gl.constexpr = False,
    RELAXED_LOAD: gl.constexpr = True,
    PAD_INTERVAL: gl.constexpr = 1024,
    SLOT_U32: gl.constexpr = False,
    KV_LDS_PAD: gl.constexpr = 0,
    UNPEEL: gl.constexpr = False,
    # XCD count to remap program ids over (see _xcd_work); 0 keeps grid order.
    XCD_REMAP: gl.constexpr = 0,
    # fp8_dsv4_mla walk: gather a tile ahead (see _dsv4_segment)
    DSV4_PREFETCH: gl.constexpr = False,
    # Output epilogue (no SPLIT_K; else the reduce's): INV_ROPE un-rotates the
    # trailing ROPE_DIM lanes (pos_ptr [C], cos_sin_ptr [P, ROPE_DIM] f32 cos | sin);
    # OUT_MXFP8 stores e4m3 plus an E8M0 byte per 32 lanes (out_scale_ptr [C, H*S/32]).
    pos_ptr=None,
    cos_sin_ptr=None,
    cs_stride: gl.constexpr = 0,
    out_scale_ptr=None,
    os_stride0: gl.constexpr = 0,
    INV_ROPE: gl.constexpr = False,
    OUT_MXFP8: gl.constexpr = False,
    # PERSIST (DSV4_BIG only): a 1-D grid of persist_stride programs walking the
    # num_tokens tokens; each XCD takes a contiguous token range (see the walk).
    num_tokens=0,
    persist_stride=1,
    PERSIST: gl.constexpr = False,
    # Under PERSIST, load the next token's Q under this token's epilogue.
    PERSIST_PREFETCH_Q: gl.constexpr = True,
):
    """One program = (query, split, head-block). Two-loop: main (SWA) then
    extra (top-k). Without SPLIT_K it writes the output directly; otherwise it
    stores un-normalized partials for the reduce kernel."""
    NUM_WARPS: gl.constexpr = gl.num_warps()
    # Some segment takes _dsv4_segment (see _segment).
    DSV4_WALK: gl.constexpr = MAIN_FMT == "fp8_dsv4_mla" or (
        HAS_EXTRA and EXTRA_FMT == "fp8_dsv4_mla"
    )
    # Staged walks on 16x16x32: per-tensor fp8, and bf16 with the rope inside.
    # Rope-appended rows with sentinels keep 16x16x16 up to 16 heads (register-bound).
    # bf16 16x16x32 is gfx950's; gfx942 tops out at 16x16x16.
    STAGED_K32: gl.constexpr = is_hip_cdna4() and (
        (
            MAIN_FMT == "fp8_scalar"
            and ((not HAS_EXTRA) or EXTRA_FMT == "fp8_scalar")
            and not (ROPE_SEPARATE and HAS_INVALID and BLOCK_M <= 16)
        )
        or (
            MAIN_FMT == "bf16"
            and not ROPE_SEPARATE
            and ((not HAS_EXTRA) or EXTRA_FMT == "bf16")
        )
    )
    BF16_GATHER: gl.constexpr = STAGED_K32 and MAIN_FMT == "bf16"
    # The 64-head, no-split dsv4 instance (prefill: one token per program, both
    # segments fp8_dsv4_mla).
    DSV4_BIG: gl.constexpr = (
        BLOCK_M == 64
        and HAS_EXTRA
        and not SPLIT_K
        and not ADAPTIVE_SPLITS
        and MAIN_FMT == "fp8_dsv4_mla"
        and EXTRA_FMT == "fp8_dsv4_mla"
    )
    gl.static_assert(
        UNI_TILE or (MAIN_FMT != "fp8_scalar" and MAIN_FMT != "fp8_dsv32_mla"),
        "tensor/dsmla formats require UNI_TILE=1",
    )
    gl.static_assert(
        UNI_TILE or (EXTRA_FMT != "fp8_scalar" and EXTRA_FMT != "fp8_dsv32_mla"),
        "tensor/dsmla formats require UNI_TILE=1",
    )
    gl.static_assert(
        (not ROPE_SEPARATE) or (MAIN_FMT != "fp8_dsv4_mla" and MAIN_FMT != "fp8_g64"),
        "dsv4/uniform formats carry rope inside the KV buffer (ROPE_SEPARATE=False)",
    )
    gl.static_assert(
        MAIN_FMT != "fp8_dsv32_mla" or ROPE_SEPARATE,
        "fp8_dsv32_mla is a separated-rope (MLA) format",
    )
    # No rope means no rope buffer, and the packed formats all define a rope tail.
    gl.static_assert(
        ROPE_DIM > 0 or not ROPE_SEPARATE,
        "ROPE_DIM=0 is the rope-free geometry; it needs ROPE_SEPARATE=False",
    )
    gl.static_assert(
        ROPE_DIM > 0
        or (
            MAIN_FMT != "fp8_dsv4_mla"
            and MAIN_FMT != "fp8_dsv32_mla"
            and (
                not HAS_EXTRA
                or (EXTRA_FMT != "fp8_dsv4_mla" and EXTRA_FMT != "fp8_dsv32_mla")
            )
        ),
        "fp8_dsv4_mla/fp8_dsv32_mla rows carry a rope tail; ROPE_DIM=0 is "
        "inconsistent",
    )
    # The fp8 path needs one positive scalar scale per cache, since that is what
    # folds outside the loop, and the arch's own fp8 code points (FP8_TY), which
    # is what the matrix core reads.
    gl.static_assert(
        (not FP8_MFMA)
        or (MAIN_FMT == "fp8_scalar" and (not HAS_EXTRA or EXTRA_FMT == "fp8_scalar")),
        "FP8_MFMA requires the per-tensor fp8 format on every segment",
    )
    # The direct-to-LDS path stages raw code points, needs the clamped (branch-free)
    # tail, and carries no per-tile validity vector.
    # TODO(has_invalid): the sentinel restriction is conservative, not fundamental.
    gl.static_assert(
        (not ASYNC_LDS)
        or (FP8_MFMA and UNI_TILE and not HAS_INVALID and not HAS_EXTRA),
        "ASYNC_LDS requires FP8_MFMA + UNI_TILE, no -1 sentinels, one segment",
    )
    gl.static_assert(
        (not UNPEEL) or UNI_TILE,
        "UNPEEL prefetches past the last tile, which only UNI_TILE's clamp keeps in range",
    )
    gl.static_assert(
        (not DSV4_WALK) or (UNI_TILE and not ASYNC_LDS and not FP8_MFMA),
        "fp8_dsv4_mla takes the pipelined UNI_TILE walk (bf16 dots)",
    )
    gl.static_assert(
        (not INV_ROPE) or (ROPE_DIM > 0 and not ROPE_SEPARATE),
        "INV_ROPE needs the rope lanes inside the output row",
    )
    if SLOT_U32:
        # No-op given the pitch guarantee; lets block * cs0 use a 24-bit multiply.
        main_cs0 = main_cs0 & 0xFFFFFF
        extra_cs0 = extra_cs0 & 0xFFFFFF
    # Row bases are block*cs0 + pos*TOK with runtime block/pos, so divisibility
    # analysis sees 1-byte alignment unless the driver vouches for cs0.
    if CS0_ALIGN > 1:
        main_cs0 = gl.multiple_of(main_cs0, CS0_ALIGN)
        extra_cs0 = gl.multiple_of(extra_cs0, CS0_ALIGN)
    # GRID_ORDER names the launch axes in grid-dim order; dim 0 varies fastest,
    # which decides XCD/L2 sharing.
    if XCD_REMAP > 0:
        query_idx, split_id, pid_h = _xcd_work(GRID_ORDER, XCD_REMAP, SPLIT_K)
    else:
        query_idx = gl.program_id(GRID_ORDER.index("q"))
        split_id = gl.program_id(GRID_ORDER.index("s"))
        pid_h = gl.program_id(GRID_ORDER.index("h"))

    cfg = Cfg(
        BLOCK_M,
        BLOCK_K,
        HEAD_SIZE,
        ROPE_DIM,
        ROPE_SEPARATE,
        NUM_WARPS,
        UNI_TILE,
        HAS_INVALID,
        HEAD_ALIGNED,
        IDX_BUFFER_LOAD,
        FP8_MFMA,
        GATHER_CACHE,
        IDX_CACHE,
        ASYNC_LDS,
        RELAXED_LOAD,
        PAD_INTERVAL,
        SLOT_U32,
        KV_LDS_PAD,
        UNPEEL,
        DSV4_WALK,
        CS0_ALIGN >= 4,
        STAGED_K32,
        BF16_GATHER,
        FP8_FNUZ,
    )
    gl.static_assert(
        not is_hip_cdna3() or cfg.FP8_TY == gl.float8e4b8,
        "CDNA3 reads fp8 as e4m3fnuz; FP8_FNUZ must be set",
    )
    main_fmt = Fmt(
        cfg,
        MAIN_FMT,
        MAIN_BLOCK_SIZE,
        MAIN_USE_BUFFER_LOAD,
        DEQ,
        NOPE_DIM,
        NOPE_CHUNK,
        CHUNK_AXIS,
    )
    extra_fmt = Fmt(
        cfg,
        EXTRA_FMT,
        EXTRA_BLOCK_SIZE,
        EXTRA_USE_BUFFER_LOAD,
        DEQ,
        NOPE_DIM,
        NOPE_CHUNK,
        CHUNK_AXIS,
    )

    if PERSIST:
        # Persistent DSV4_BIG walk: one program per CU loops over tokens, so the
        # per-token prologue (indptr, Q, tile-0 slot ids) and wave launch are not
        # paid cold for each of the ~16K tokens. Per-token math is the code below.
        gl.static_assert(
            DSV4_BIG
            and cfg.Q_LDS
            and not ROPE_SEPARATE
            and not FP8_MFMA
            and not Q_FP8
            and not HAS_LSE
            and (INV_ROPE or OUT_MXFP8),
            "PERSIST is the DSV4_BIG bf16 prefill walk with the fused epilogue",
        )
        P_RCP_LN2: gl.constexpr = 1.4426950408889634
        p_qk_scale = scale * P_RCP_LN2
        p_offs_m_q = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, cfg.blocked_q))
        p_offs_d_q = gl.arange(0, HEAD_SIZE, layout=gl.SliceLayout(0, cfg.blocked_q))
        p_h_mask_q = p_offs_m_q < num_heads
        p_h_k_slot = gl.arange(0, BLOCK_K, layout=cfg.slot_l)
        p_h_k_rope = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, cfg.gather_rope_l))
        p_h_k_col = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, cfg.qk_layout))
        p_offs_m_pv = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, cfg.pv_layout))
        p_head_mask_pv = p_offs_m_pv < num_heads
        P_EPI_L: gl.constexpr = gl.BlockedLayout(
            [1, 32], [16, 4], [NUM_WARPS // cfg.N_WARPS, cfg.N_WARPS], [1, 0]
        )
        P_CS_L: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
        P_CS_SL: gl.constexpr = gl.SwizzledSharedLayout(
            vec=1, per_phase=1, max_phase=1, order=[0]
        )
        # Token walk. Workgroups are dispatched round-robin over the XCDs by
        # linear id, so XCD x holds programs x, x + 8, ... When the grid is a
        # multiple of the XCD count (and is the stride), XCD x instead owns the
        # contiguous token range [x * per_xcd, (x + 1) * per_xcd) and its
        # programs walk it with stride grid / 8: every token sharing a window
        # or many top-k rows with its neighbours runs on the same L2, and each
        # round reuses the previous round's rows. Max tokens per program is
        # ceil(ceil(N / 8) / (grid / 8)) = ceil(N / grid), as before.
        P_NUM_XCDS: gl.constexpr = 8
        # Q and the output are touched once per token; stream them past L2 so
        # the gathered KV rows that neighbouring tokens reuse stay resident.
        P_STREAM: gl.constexpr = ".cs"
        P_Q_CACHE: gl.constexpr = ".cs"
        p_pid = gl.program_id(0)
        p_npg = gl.num_programs(0)
        if (p_npg % P_NUM_XCDS == 0) & (p_npg == persist_stride):
            p_per_xcd = (num_tokens + P_NUM_XCDS - 1) // P_NUM_XCDS
            p_xcd = p_pid % P_NUM_XCDS
            p_start = p_xcd * p_per_xcd + p_pid // P_NUM_XCDS
            p_end = gl.minimum((p_xcd + 1) * p_per_xcd, num_tokens)
            p_stride = p_npg // P_NUM_XCDS
        else:
            p_start = p_pid
            p_end = num_tokens
            p_stride = persist_stride
        # Token p_start's prologue issues here; every later token's issues under
        # the previous token's epilogue (bottom of the loop), carried in
        # registers. Clamped so an empty program still loads in range.
        p_tok0 = gl.minimum(p_start, num_tokens - 1)
        n_main_start = gl.load(main_indptr_ptr + p_tok0)
        n_main_len = gl.load(main_indptr_ptr + p_tok0 + 1) - n_main_start
        n_extra_start = gl.load(extra_indptr_ptr + p_tok0)
        n_extra_len = gl.load(extra_indptr_ptr + p_tok0 + 1) - n_extra_start
        # The sink is per head and token-invariant: one load per program.
        if HAS_SINK:
            p_sink = (
                gl.amd.cdna4.buffer_load(
                    ptr=attn_sink_ptr,
                    offsets=p_offs_m_pv,
                    mask=p_head_mask_pv,
                    other=float("-inf"),
                ).to(gl.float32)
                * P_RCP_LN2
            )
        # Token scalars run two tokens ahead: the loads for the token after
        # next issue in the tail, before the output stores, so the
        # readfirstlane's vmcnt wait never covers a store (vmcnt counts both).
        p_tok1 = gl.minimum(p_start + p_stride, num_tokens - 1)
        nn_main_start = gl.load(main_indptr_ptr + p_tok1)
        nn_main_len = gl.load(main_indptr_ptr + p_tok1 + 1) - nn_main_start
        nn_extra_start = gl.load(extra_indptr_ptr + p_tok1)
        nn_extra_len = gl.load(extra_indptr_ptr + p_tok1 + 1) - nn_extra_start
        if INV_ROPE:
            n_pos = gl.load(pos_ptr + p_tok0).to(gl.int32)
            nn_pos = gl.load(pos_ptr + p_tok1).to(gl.int32)
        if PERSIST_PREFETCH_Q:
            n_q = gl.amd.cdna4.buffer_load(
                ptr=q_ptr,
                offsets=(
                    p_tok0 * q_stride0
                    + p_offs_m_q[:, None] * q_stride1
                    + p_offs_d_q[None, :]
                ).to(gl.int32),
                mask=p_h_mask_q[:, None],
                other=0.0,
                cache=P_Q_CACHE,
            )
        n_mg, n_mr, n_mc = _dsv4_slot_ids(
            cfg,
            main_indices_ptr + n_main_start,
            0,
            n_main_len,
            p_h_k_slot,
            p_h_k_rope,
            p_h_k_col,
            True,
        )
        n_eg, n_er, n_ec = _dsv4_slot_ids(
            cfg,
            extra_indices_ptr + n_extra_start,
            0,
            n_extra_len,
            p_h_k_slot,
            p_h_k_rope,
            p_h_k_col,
            True,
        )
        for tok in range(p_start, p_end, p_stride):
            t_main_start = n_main_start
            t_main_len = n_main_len
            t_extra_start = n_extra_start
            t_extra_len = n_extra_len
            if PERSIST_PREFETCH_Q:
                t_q = n_q
            else:
                t_q = gl.amd.cdna4.buffer_load(
                    ptr=q_ptr,
                    offsets=(
                        tok * q_stride0
                        + p_offs_m_q[:, None] * q_stride1
                        + p_offs_d_q[None, :]
                    ).to(gl.int32),
                    mask=p_h_mask_q[:, None],
                    other=0.0,
                    cache=P_Q_CACHE,
                )
            t_main_ids0 = (n_mg, n_mr, n_mc)
            t_extra_ids0 = (n_eg, n_er, n_ec)
            # Next token (clamped: the last iteration's prefetch is in range and
            # unused). Its indptr scalars (and this token's position) arrived
            # in the previous token's tail; nothing waits here.
            nxt = gl.minimum(tok + p_stride, num_tokens - 1)
            n_main_start = nn_main_start
            n_main_len = nn_main_len
            n_extra_start = nn_extra_start
            n_extra_len = nn_extra_len
            if INV_ROPE:
                t_pos = n_pos
                n_pos = nn_pos
                # This token's cos | sin, expanded to HEAD_SIZE // 2 pairs each
                # (NoPE: cos 1, sin 0), one value per lane: issued now, its
                # latency is hidden behind the whole token.
                t_cs_j = gl.arange(0, HEAD_SIZE, layout=P_CS_L)
                t_cs_k = t_cs_j % (HEAD_SIZE // 2) - (HEAD_SIZE - ROPE_DIM) // 2
                t_cs_cos = t_cs_j < HEAD_SIZE // 2
                t_cs_vals = gl.amd.cdna4.buffer_load(
                    ptr=cos_sin_ptr + t_pos.to(gl.int64) * cs_stride,
                    offsets=gl.where(t_cs_cos, t_cs_k, t_cs_k + ROPE_DIM // 2),
                    mask=t_cs_k >= 0,
                    other=0.0,
                )
                t_cs_vals = gl.where(t_cs_cos & (t_cs_k < 0), 1.0, t_cs_vals)
                t_cs_smem = gl.allocate_shared_memory(
                    t_cs_vals.dtype, [HEAD_SIZE], P_CS_SL
                )
            t_q_dot = gl.allocate_shared_memory(
                gl.bfloat16, [BLOCK_M, HEAD_SIZE], cfg.q_shared
            )
            t_q_dot.store(t_q.to(gl.bfloat16))
            t_m_i = gl.full(
                [BLOCK_M],
                float("-inf"),
                gl.float32,
                layout=gl.SliceLayout(1, cfg.qk_layout),
            )
            t_l_i = gl.zeros(
                [BLOCK_M], gl.float32, layout=gl.SliceLayout(1, cfg.qk_layout)
            )
            t_acc = gl.zeros([BLOCK_M, HEAD_SIZE], gl.float32, layout=cfg.pv_layout)
            t_kv_smem = gl.allocate_shared_memory(
                gl.bfloat16, [BLOCK_K, HEAD_SIZE], cfg.kv_shared
            )
            t_red_smem = gl.allocate_shared_memory(
                gl.float32,
                [2 * BLOCK_M, cfg.N_WARPS],
                gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0]),
            )
            # Both segments take the peeled dsv4 walk: l stays per element
            # from the main segment into the extra one.
            P_L2D: gl.constexpr = (
                (not DSV4_PREFETCH)
                and BLOCK_M == 64
                and (not cfg.FP8_MFMA)
                and (not cfg.ASYNC_LDS)
                and main_fmt.KIND == "fp8_dsv4_mla"
                and extra_fmt.KIND == "fp8_dsv4_mla"
            )
            t_main_seg = Seg(
                main_fmt,
                main_cache_ptr,
                main_cache_bf16_ptr,
                main_cache_ptr,
                main_indices_ptr,
                t_main_start,
                main_cs0,
                main_num_rows,
                t_main_start,
            )
            t_m_i, t_l_i, t_acc = _segment(
                cfg,
                t_main_seg,
                t_q_dot,
                t_q_dot,
                0,
                t_main_len,
                t_m_i,
                t_l_i,
                t_acc,
                p_head_mask_pv,
                p_qk_scale,
                1.0,
                t_kv_smem,
                t_kv_smem,
                t_red_smem,
                DSV4_PREFETCH,
                DSV4_BIG,
                t_main_ids0,
                False,
                False,
                P_L2D,
            )
            t_extra_seg = Seg(
                extra_fmt,
                extra_cache_ptr,
                extra_cache_bf16_ptr,
                extra_cache_ptr,
                extra_indices_ptr,
                t_extra_start,
                extra_cs0,
                extra_num_rows,
                t_extra_start,
            )
            t_m_i, t_l_i, t_acc = _segment(
                cfg,
                t_extra_seg,
                t_q_dot,
                t_q_dot,
                0,
                t_extra_len,
                t_m_i,
                t_l_i,
                t_acc,
                p_head_mask_pv,
                p_qk_scale,
                1.0,
                t_kv_smem,
                t_kv_smem,
                t_red_smem,
                DSV4_PREFETCH,
                DSV4_BIG,
                t_extra_ids0,
                True,
                P_L2D,
                False,
            )
            # Next token's Q and tile-0 slot ids, in the epilogue's shadow.
            if PERSIST_PREFETCH_Q:
                n_q = gl.amd.cdna4.buffer_load(
                    ptr=q_ptr,
                    offsets=(
                        nxt * q_stride0
                        + p_offs_m_q[:, None] * q_stride1
                        + p_offs_d_q[None, :]
                    ).to(gl.int32),
                    mask=p_h_mask_q[:, None],
                    other=0.0,
                    cache=P_Q_CACHE,
                )
            n_mg, n_mr, n_mc = _dsv4_slot_ids(
                cfg,
                main_indices_ptr + n_main_start,
                0,
                n_main_len,
                p_h_k_slot,
                p_h_k_rope,
                p_h_k_col,
                True,
            )
            n_eg, n_er, n_ec = _dsv4_slot_ids(
                cfg,
                extra_indices_ptr + n_extra_start,
                0,
                n_extra_len,
                p_h_k_slot,
                p_h_k_rope,
                p_h_k_col,
                True,
            )
            if not INV_ROPE:
                t_cs_row = cos_sin_ptr
            t_m_pv = gl.convert_layout(t_m_i, gl.SliceLayout(1, cfg.pv_layout))
            t_l_pv = gl.convert_layout(t_l_i, gl.SliceLayout(1, cfg.pv_layout))
            if HAS_SINK:
                t_m_final = _max2(t_m_pv, p_sink)
                t_alpha = gl.exp2(t_m_pv - t_m_final)
                t_l_final = t_l_pv * t_alpha + gl.exp2(p_sink - t_m_final)
                # alpha and 1/l folded: one pass over acc.
                t_scale = t_alpha / t_l_final
            else:
                t_scale = 1.0 / t_l_pv
            t_out = t_acc * t_scale[:, None]
            if INV_ROPE:
                t_cs_row = cos_sin_ptr + t_pos.to(gl.int64) * cs_stride
            # Scalars of the token after next (clamped like nxt), issued before
            # this token's output stores. pos is carried as int32: an int64
            # carry made cs_row look divergent and waterfalled the cos | sin
            # buffer loads.
            nn = gl.minimum(tok + 2 * p_stride, num_tokens - 1)
            nn_main_start = gl.load(main_indptr_ptr + nn)
            nn_main_len = gl.load(main_indptr_ptr + nn + 1) - nn_main_start
            nn_extra_start = gl.load(extra_indptr_ptr + nn)
            nn_extra_len = gl.load(extra_indptr_ptr + nn + 1) - nn_extra_start
            if INV_ROPE:
                nn_pos = gl.load(pos_ptr + nn).to(gl.int32)
            _epilogue_store_pre(
                t_out,
                out_ptr,
                out_stride0,
                out_stride1,
                tok,
                num_heads,
                P_EPI_L,
                t_cs_row,
                out_scale_ptr,
                os_stride0,
                INV_ROPE,
                OUT_MXFP8,
                ROPE_DIM,
                P_STREAM,
                t_cs_vals if INV_ROPE else None,
                t_cs_smem if INV_ROPE else None,
            )
        return

    h_off = pid_h * BLOCK_M

    # Segment lengths issue first: they gate the three-deep memory chain
    # (indptr -> indices -> cache), and Q is independent of all of it.
    main_start = gl.load(main_indptr_ptr + query_idx)
    main_end = gl.load(main_indptr_ptr + query_idx + 1)
    if HAS_EXTRA:
        extra_start = gl.load(extra_indptr_ptr + query_idx)
        extra_end = gl.load(extra_indptr_ptr + query_idx + 1)
        extra_len = extra_end - extra_start
    else:
        extra_start = 0
        extra_len = 0
    main_len = main_end - main_start

    # exp2 softmax
    RCP_LN2: gl.constexpr = 1.4426950408889634
    LN2: gl.constexpr = 0.6931471805599453
    qk_scale = scale * RCP_LN2
    main_qk_scale = qk_scale
    main_v_scale = 1.0
    if MAIN_FMT == "fp8_scalar":
        main_k_scale = gl.load(main_scl_ptr)
        main_qk_scale = qk_scale * main_k_scale
        main_v_scale = main_k_scale
    extra_qk_scale = qk_scale
    extra_v_scale = 1.0
    if HAS_EXTRA and EXTRA_FMT == "fp8_scalar":
        extra_k_scale = gl.load(extra_scl_ptr)
        extra_qk_scale = qk_scale * extra_k_scale
        extra_v_scale = extra_k_scale

    # Load Q. ROPE_SEPARATE loads the two pieces separately (the combined
    # width is not a pow-2 arange), each converted to its dot layout.
    offs_m_q = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, cfg.blocked_q))
    offs_d_q = gl.arange(0, HEAD_SIZE, layout=gl.SliceLayout(0, cfg.blocked_q))
    h_q = h_off + offs_m_q
    h_mask_q = h_q < num_heads
    q_off = (query_idx * q_stride0 + h_q[:, None] * q_stride1 + offs_d_q[None, :]).to(
        gl.int32
    )
    q = gl.amd.cdna4.buffer_load(
        ptr=q_ptr, offsets=q_off, mask=h_mask_q[:, None], other=0.0, cache=Q_CACHE
    )
    if DSV4_BIG:
        # Both segments' tile-0 slot ids (lo = 0, no split) issue in the Q
        # load's shadow, ahead of the Q LDS store's wait, instead of after it.
        h_k_slot = gl.arange(0, BLOCK_K, layout=cfg.slot_l)
        h_k_rope = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(1, cfg.gather_rope_l))
        h_k_col = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, cfg.qk_layout))
        main_ids0 = _dsv4_slot_ids(
            cfg,
            main_indices_ptr + main_start,
            0,
            main_len,
            h_k_slot,
            h_k_rope,
            h_k_col,
            True,
        )
        extra_ids0 = _dsv4_slot_ids(
            cfg,
            extra_indices_ptr + extra_start,
            0,
            extra_len,
            h_k_slot,
            h_k_rope,
            h_k_col,
            True,
        )
    else:
        main_ids0 = None
        extra_ids0 = None
    if FP8_MFMA and not Q_FP8:
        # bf16 q: quantize here, one e4m3 scale for this program's whole Q tile
        # (nope and rope), so the fold below is one extra factor on qk_scale.
        q_amax = gl.max(gl.max(gl.abs(q).to(gl.float32), axis=1), axis=0)
    if cfg.Q_LDS:
        q_dot = gl.allocate_shared_memory(
            gl.bfloat16, [BLOCK_M, HEAD_SIZE], cfg.q_shared
        )
        q_dot.store(q.to(gl.bfloat16))
    else:
        q_dot = gl.convert_layout(q, cfg.q_layout)
    if ROPE_SEPARATE:
        offs_d_qr = gl.arange(0, ROPE_DIM, layout=gl.SliceLayout(0, cfg.blocked_q))
        qr_off = (
            query_idx * q_stride0
            + h_q[:, None] * q_stride1
            + HEAD_SIZE
            + offs_d_qr[None, :]
        ).to(gl.int32)
        q_rope = gl.amd.cdna4.buffer_load(
            ptr=q_ptr, offsets=qr_off, mask=h_mask_q[:, None], other=0.0, cache=Q_CACHE
        )
        q_rope_dot = gl.convert_layout(q_rope, cfg.q_layout)
    else:
        q_rope_dot = q_dot  # unused (single-buffer QK) -> DCE'd

    if Q_FP8:
        # Nothing to quantize
        q_scale = gl.load(q_scl_ptr)
        if not FP8_MFMA:
            # fp8 -> bf16 is exact; Q_LDS stored it as bf16 already.
            if not cfg.Q_LDS:
                q_dot = gl.convert_layout(q.to(gl.bfloat16), cfg.q_layout)
            if ROPE_SEPARATE:
                q_rope_dot = gl.convert_layout(q_rope.to(gl.bfloat16), cfg.q_layout)
            else:
                q_rope_dot = q_dot
        main_qk_scale = main_qk_scale * q_scale
        extra_qk_scale = extra_qk_scale * q_scale
    elif FP8_MFMA:
        if ROPE_SEPARATE:
            q_amax = gl.maximum(
                q_amax, gl.max(gl.max(gl.abs(q_rope).to(gl.float32), axis=1), axis=0)
            )
        q_amax = gl.maximum(q_amax, 1e-30)
        q_rcp = cfg.FP8_MAX / q_amax
        q_dot = gl.convert_layout(
            (q.to(gl.float32) * q_rcp).to(cfg.FP8_TY), cfg.q_layout
        )
        if ROPE_SEPARATE:
            q_rope_dot = gl.convert_layout(
                (q_rope.to(gl.float32) * q_rcp).to(cfg.FP8_TY), cfg.q_layout
            )
        else:
            q_rope_dot = q_dot
        q_scale = q_amax / cfg.FP8_MAX
        main_qk_scale = main_qk_scale * q_scale
        extra_qk_scale = extra_qk_scale * q_scale

    # head mask in pv-slice layout (for output / partial masking)
    offs_m_pv = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, cfg.pv_layout))
    h_pv = h_off + offs_m_pv
    head_mask_pv = h_pv < num_heads

    # online-softmax state
    m_i = gl.full(
        [BLOCK_M], float("-inf"), gl.float32, layout=gl.SliceLayout(1, cfg.qk_layout)
    )
    l_i = gl.zeros([BLOCK_M], gl.float32, layout=gl.SliceLayout(1, cfg.qk_layout))
    acc = gl.zeros([BLOCK_M, HEAD_SIZE], gl.float32, layout=cfg.pv_layout)

    # An fp8 buffer is half the bytes of the bf16 staging it replaces.
    SMEM_DT: gl.constexpr = cfg.FP8_TY if FP8_MFMA else gl.bfloat16
    # The LDS-DMA converts nothing, so an async buffer's element type has to be the
    # cache's own u8; the dot operands bitcast on read (free, layout-preserving).
    BUF_DT: gl.constexpr = gl.uint8 if ASYNC_LDS else SMEM_DT
    kv_smem = gl.allocate_shared_memory(BUF_DT, [BLOCK_K, HEAD_SIZE], cfg.kv_shared)
    if ROPE_SEPARATE:
        rope_smem = gl.allocate_shared_memory(
            BUF_DT, [BLOCK_K, ROPE_DIM], cfg.rope_shared
        )
    else:
        rope_smem = kv_smem  # never read as the rope buffer in this geometry
    # _dsv4_segment's row max / sum exchange.
    if DSV4_WALK:
        red_smem = gl.allocate_shared_memory(
            gl.float32,
            [2 * BLOCK_M, cfg.N_WARPS],
            gl.SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[1, 0]),
        )
    else:
        red_smem = None

    # ADAPTIVE_SPLITS: the host split count is sized for batch averages; in a
    # ragged batch the surplus programs would each gather a mostly-masked tile
    # and write a full partial. Recompute from this query's own lengths and let
    # those programs write a neutral partial (m = -inf) and leave. The reduce
    # skips them, so their part_acc never has to be written. Programs past
    # num_splits, which pad the launch, leave the same way.
    if ADAPTIVE_SPLITS:
        m_tiles = (main_len + BLOCK_K - 1) // BLOCK_K
        e_tiles = (extra_len + BLOCK_K - 1) // BLOCK_K
        work_splits = gl.minimum(
            gl.maximum(gl.maximum(m_tiles, e_tiles), 1), num_splits
        )
        main_splits = gl.minimum(gl.maximum(m_tiles, 1), work_splits)
        if split_id >= work_splits:
            pm_base = query_idx * pm_stride0 + split_id * pm_stride_s
            gl.amd.cdna4.buffer_store(
                gl.full(
                    [BLOCK_M],
                    float("-inf"),
                    gl.float32,
                    layout=gl.SliceLayout(1, cfg.pv_layout),
                ),
                ptr=part_m_ptr + pm_base,
                offsets=h_pv.to(gl.int32),
                mask=head_mask_pv,
            )
            gl.amd.cdna4.buffer_store(
                gl.zeros(
                    [BLOCK_M], gl.float32, layout=gl.SliceLayout(1, cfg.pv_layout)
                ),
                ptr=part_l_ptr + pm_base,
                offsets=h_pv.to(gl.int32),
                mask=head_mask_pv,
            )
            return
    elif SPLIT_K:
        work_splits = num_splits
        main_splits = main_num_splits
    else:
        work_splits = 1
        main_splits = 1

    # main (SWA) segment
    main_seg = Seg(
        main_fmt,
        main_cache_ptr,
        main_cache_bf16_ptr,
        main_scl_ptr if (MAIN_FMT == "fp8_dsv32_mla") else main_cache_ptr,
        main_indices_ptr,
        main_start,
        main_cs0,
        main_num_rows,
        main_start,
    )
    main_chunk = (main_len + main_splits - 1) // main_splits
    main_lo = gl.minimum(split_id * main_chunk, main_len)
    main_hi = gl.minimum(main_lo + main_chunk, main_len)
    m_i, l_i, acc = _segment(
        cfg,
        main_seg,
        q_dot,
        q_rope_dot,
        main_lo,
        main_hi,
        m_i,
        l_i,
        acc,
        head_mask_pv,
        main_qk_scale,
        main_v_scale,
        kv_smem,
        rope_smem,
        red_smem,
        DSV4_PREFETCH,
        DSV4_BIG,
        main_ids0,
    )

    if HAS_EXTRA:
        if FP8_MFMA:
            # fp8 PV accumulates raw code points and the epilogue applies the extra
            # segment's V scale: rebase the main segment's sum onto it (exact).
            acc = acc * (main_v_scale / extra_v_scale)
        extra_seg = Seg(
            extra_fmt,
            extra_cache_ptr,
            extra_cache_bf16_ptr,
            extra_scl_ptr if (EXTRA_FMT == "fp8_dsv32_mla") else extra_cache_ptr,
            extra_indices_ptr,
            extra_start,
            extra_cs0,
            extra_num_rows,
            extra_start,
        )
        extra_chunk = (extra_len + work_splits - 1) // work_splits
        extra_lo = split_id * extra_chunk
        extra_hi = gl.minimum(extra_lo + extra_chunk, extra_len)
        m_i, l_i, acc = _segment(
            cfg,
            extra_seg,
            q_dot,
            q_rope_dot,
            extra_lo,
            extra_hi,
            m_i,
            l_i,
            acc,
            head_mask_pv,
            extra_qk_scale,
            extra_v_scale,
            kv_smem,
            rope_smem,
            red_smem,
            DSV4_PREFETCH,
            DSV4_BIG,
            extra_ids0,
        )

    if FP8_MFMA:
        # The fp8 PV dot ran on raw code points and p * P_SCALE, so the V-side
        # scale and P_SCALE come off here, once per program instead of once per
        # tile. l is untouched, so out = acc*s/l is what the bf16 path computes.
        acc = acc * ((extra_v_scale if HAS_EXTRA else main_v_scale) / cfg.P_SCALE)

    # Move the row reductions into pv-slice space for output/partials.
    m_pv = gl.convert_layout(m_i, gl.SliceLayout(1, cfg.pv_layout))
    l_pv = gl.convert_layout(l_i, gl.SliceLayout(1, cfg.pv_layout))

    if not SPLIT_K:
        if HAS_SINK:
            # m_pv is in the base-2 exponent domain; lift the sink into it.
            sink = (
                gl.amd.cdna4.buffer_load(
                    ptr=attn_sink_ptr,
                    offsets=h_pv,
                    mask=head_mask_pv,
                    other=float("-inf"),
                ).to(gl.float32)
                * RCP_LN2
            )
            m_final = _max2(m_pv, sink)
            alpha = gl.exp2(m_pv - m_final)
            l_final = l_pv * alpha + gl.exp2(sink - m_final)
            acc = acc * alpha[:, None]
        else:
            m_final = m_pv
            l_final = l_pv
        one_over_l = 1.0 / l_final
        out = acc * one_over_l[:, None]
        if INV_ROPE or OUT_MXFP8:
            # The epilogue works on 32 consecutive lanes per thread, so lane pairs
            # and scale groups stay in registers.
            EPI_L: gl.constexpr = gl.BlockedLayout(
                [1, 32], [16, 4], [NUM_WARPS // cfg.N_WARPS, cfg.N_WARPS], [1, 0]
            )
            _epilogue_store(
                out,
                out_ptr,
                out_stride0,
                out_stride1,
                query_idx,
                h_off,
                num_heads,
                EPI_L,
                pos_ptr,
                cos_sin_ptr,
                cs_stride,
                out_scale_ptr,
                os_stride0,
                ROPE_DIM,
                INV_ROPE,
                OUT_MXFP8,
            )
        else:
            offs_d_o = gl.arange(0, HEAD_SIZE, layout=gl.SliceLayout(0, cfg.pv_layout))
            o_row_ptr = out_ptr + query_idx.to(gl.int64) * out_stride0  # else overflows
            o_off = (h_pv[:, None] * out_stride1 + offs_d_o[None, :]).to(gl.int32)
            gl.amd.cdna4.buffer_store(
                out.to(out_ptr.dtype.element_ty),
                ptr=o_row_ptr,
                offsets=o_off,
                mask=head_mask_pv[:, None],
            )
        if HAS_LSE:
            # m is base-2, so sum_j exp(s_j) = 2^m * l and ln of it is
            # (m + log2 l) * ln2. A fully masked row keeps -inf, not NaN.
            gl.amd.cdna4.buffer_store(
                (m_final + gl.log2(l_final)) * LN2,
                ptr=lse_ptr + query_idx * num_heads,
                offsets=h_pv.to(gl.int32),
                mask=head_mask_pv,
            )
    else:
        # Un-normalized partials for the reduce kernel; m stays in the base-2
        # exponent domain (the triton reduce's convention too).
        pm_base = query_idx * pm_stride0 + split_id * pm_stride_s
        gl.amd.cdna4.buffer_store(
            m_pv,
            ptr=part_m_ptr + pm_base,
            offsets=h_pv.to(gl.int32),
            mask=head_mask_pv,
            cache=PART_STORE_CACHE,
        )
        gl.amd.cdna4.buffer_store(
            l_pv,
            ptr=part_l_ptr + pm_base,
            offsets=h_pv.to(gl.int32),
            mask=head_mask_pv,
            cache=PART_STORE_CACHE,
        )
        offs_d_a = gl.arange(0, HEAD_SIZE, layout=gl.SliceLayout(0, cfg.pv_layout))
        a_row_ptr = part_acc_ptr + query_idx.to(gl.int64) * pa_stride0  # else overflows
        a_off = (
            split_id * pa_stride_s + h_pv[:, None] * pa_stride_h + offs_d_a[None, :]
        ).to(gl.int32)
        # Follow part_acc's own dtype: bf16 halves the partial HBM traffic.
        gl.amd.cdna4.buffer_store(
            acc.to(part_acc_ptr.dtype.element_ty),
            ptr=a_row_ptr,
            offsets=a_off,
            mask=head_mask_pv[:, None],
            cache=PART_STORE_CACHE,
        )


@gluon.constexpr_function
def _next_pow2(n):
    return 1 << (n - 1).bit_length()


_sparse_mla_reduce_repr = make_kernel_repr(
    "_sparse_mla_reduce",
    ["BLOCK_M", "HEAD_SIZE", "NUM_SPLITS"],
)


# Callers pass position slices at any offset.
@gluon.jit(repr=_sparse_mla_reduce_repr, do_not_specialize_on_alignment=["pos_ptr"])
def _sparse_mla_reduce(
    part_m_ptr,
    part_l_ptr,
    part_acc_ptr,
    attn_sink_ptr,
    out_ptr,
    out_stride0: gl.constexpr,
    out_stride1: gl.constexpr,
    pm_stride0: gl.constexpr,
    pm_stride_s: gl.constexpr,
    pa_stride0: gl.constexpr,
    pa_stride_s: gl.constexpr,
    pa_stride_h: gl.constexpr,
    num_heads: gl.constexpr,
    HAS_SINK: gl.constexpr,
    HEAD_SIZE: gl.constexpr,
    BLOCK_M: gl.constexpr,
    NUM_SPLITS: gl.constexpr,
    HEAD_ALIGNED: gl.constexpr,
    ADAPTIVE_SPLITS: gl.constexpr,
    lse_ptr=None,
    HAS_LSE: gl.constexpr = False,
    # Output epilogue, as in _sparse_mla
    pos_ptr=None,
    cos_sin_ptr=None,
    cs_stride: gl.constexpr = 0,
    out_scale_ptr=None,
    os_stride0: gl.constexpr = 0,
    ROPE_DIM: gl.constexpr = 0,
    INV_ROPE: gl.constexpr = False,
    OUT_MXFP8: gl.constexpr = False,
):
    """Split-KV combine: merge per-split partials, fold the sink, write the
    output. Identical for both geometries (partials are HEAD_SIZE = V wide).
    Grid: (num_queries, heads_blocks); the combine is pure bandwidth, so
    BLOCK_M is sized for workgroup count, not for the attention kernel's tile."""
    NUM_WARPS: gl.constexpr = gl.num_warps()
    RCP_LN2: gl.constexpr = 1.4426950408889634
    LN2: gl.constexpr = 0.6931471805599453
    query_idx = gl.program_id(0)
    pid_h = gl.program_id(1)

    # Splits run along dim 0 of one [SPLITS_PAD, HEAD_SIZE] tile, so every
    # split's partial is loaded at once and summed across lanes: one memory
    # round trip per head, where walking the splits paid one per split.
    SPLITS_PAD: gl.constexpr = _next_pow2(NUM_SPLITS)
    TS: gl.constexpr = min(8, SPLITS_PAD)
    TILE: gl.constexpr = gl.BlockedLayout(
        size_per_thread=[SPLITS_PAD // TS, 8],
        threads_per_warp=[TS, 64 // TS],
        warps_per_cta=[1, NUM_WARPS],
        order=[1, 0],
    )
    split_l: gl.constexpr = gl.SliceLayout(1, TILE)  # [SPLITS_PAD]
    dim_l: gl.constexpr = gl.SliceLayout(0, TILE)  # [HEAD_SIZE]
    offs_s = gl.arange(0, SPLITS_PAD, layout=split_l)
    offs_d = gl.arange(0, HEAD_SIZE, layout=dim_l)
    split_ok = offs_s < NUM_SPLITS

    neg_inf = float("-inf")
    # The epilogue spreads the row over every lane: the summed tile repeats it
    # on every split lane.
    EPI_L: gl.constexpr = gl.BlockedLayout(
        [1, max(2, HEAD_SIZE // (64 * NUM_WARPS))], [1, 64], [1, NUM_WARPS], [1, 0]
    )
    query_idx64 = query_idx.to(gl.int64)  # 32-bit offset would overflow
    pm_row_ptr = part_m_ptr + query_idx64 * pm_stride0
    pl_row_ptr = part_l_ptr + query_idx64 * pm_stride0
    pa_row_ptr = part_acc_ptr + query_idx64 * pa_stride0
    for mi in gl.static_range(BLOCK_M):
        h = pid_h * BLOCK_M + mi
        live = split_ok & (h < num_heads)
        stat_off = offs_s * pm_stride_s + h
        m_s = gl.amd.cdna4.buffer_load(
            ptr=pm_row_ptr, offsets=stat_off, mask=live, other=neg_inf, cache=".cg"
        )
        l_s = gl.amd.cdna4.buffer_load(
            ptr=pl_row_ptr, offsets=stat_off, mask=live, other=0.0, cache=".cg"
        )
        # Issued before the weights exist: nothing in the address depends on them.
        a_off = (offs_s[:, None] * pa_stride_s + h * pa_stride_h + offs_d[None, :]).to(
            gl.int32
        )
        acc_s = gl.amd.cdna4.buffer_load(
            ptr=pa_row_ptr,
            offsets=a_off,
            mask=live[:, None],
            other=0.0,
            cache=".cg",
        )

        m_final = gl.max(m_s, axis=0)  # base-2 exponent domain
        if HAS_SINK:
            scaled_sink = gl.load(attn_sink_ptr + h).to(gl.float32) * RCP_LN2
            m_final = _max2(m_final, scaled_sink)
        # A split the adaptive count left unused keeps m = -inf and an
        # uninitialized part_acc, so it must add exactly zero, not 0 * garbage.
        used = m_s > neg_inf
        w = gl.where(used, gl.exp2(m_s - m_final), 0.0)
        l_final = gl.sum(w * l_s, axis=0)
        if HAS_SINK:
            l_final = l_final + gl.exp2(scaled_sink - m_final)
        part = gl.where(used[:, None], w[:, None] * acc_s.to(gl.float32), 0.0)
        acc = gl.sum(part, axis=0)

        if HAS_LSE:
            gl.store(
                lse_ptr + query_idx64 * num_heads + h,
                (m_final + gl.log2(l_final)) * LN2,
                mask=h < num_heads,
            )
        # One reciprocal per row instead of a per-element f32 divide. A row with
        # no key in any split (and no sink) has l = 0 and comes out 0, not NaN.
        out = acc * gl.where(l_final > 0.0, 1.0 / l_final, 0.0)
        if INV_ROPE or OUT_MXFP8:
            _epilogue_store(
                gl.expand_dims(out, 0),
                out_ptr,
                out_stride0,
                out_stride1,
                query_idx,
                h,
                num_heads,
                EPI_L,
                pos_ptr,
                cos_sin_ptr,
                cs_stride,
                out_scale_ptr,
                os_stride0,
                ROPE_DIM,
                INV_ROPE,
                OUT_MXFP8,
            )
        else:
            o_row_ptr = out_ptr + query_idx.to(gl.int64) * out_stride0  # else overflows
            o_off = (h * out_stride1 + offs_d).to(gl.int32)
            gl.amd.cdna4.buffer_store(
                out.to(out_ptr.dtype.element_ty),
                ptr=o_row_ptr,
                offsets=o_off,
                mask=(offs_d < HEAD_SIZE) & (h < num_heads),
            )
