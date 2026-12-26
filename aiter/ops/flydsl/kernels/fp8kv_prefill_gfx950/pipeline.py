# SPDX-License-Identifier: MIT
# Copyright (c) 2025 FlyDSL Project Contributors
# Modifications Copyright (C) 2026 Advanced Micro Devices, Inc.
# Adapted from aiter/ops/flydsl/kernels/fmha_gfx950/pipeline.py.

"""Per-block forward pass: shared primitives, traits, and the kernel context."""

from dataclasses import dataclass

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import fly, llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec
from flydsl.expr.utils.arith import _to_raw as as_mlir_value

from aiter.ops.flydsl.kernels import buffer_ops

_LOG2E = 1.4426950408889634

_LN2 = 1.0 / _LOG2E

LDS_BYTES_GFX950 = 160 * 1024

# LDS ring (tile % RING) of e4m3 V DMA targets and bf16 K / V MFMA operand images (op_lds); 160 KiB in all.
RING = 4
VF8_TILE_BYTES = 8192
IMG_TILE_BYTES = 16384


# The dual-wave 8-wave CTA fixes the q-block height; callers need it to count
# q-blocks before any traits object exists.
DUALWAVE_SWP_BLOCK_M = 256


def _read_exec_i64():
    """Read the current wave exec mask, matching Clang's builtin lowering."""
    true_i1 = fx.Boolean(True).ir_value()
    return rocdl.ballot(T.i64, true_i1)


def _ds_read_tr8_b64_imm(result_type, addr_i32, imm_offset=0):
    imm = int(imm_offset)
    raw_type = T.vec(2, T.i32)
    raw = llvm.inline_asm(
        raw_type,
        [as_mlir_value(addr_i32)],
        f"ds_read_b64_tr_b8 $0, $1 offset:{imm}\n",
        "=v,v,~{memory}",
        has_side_effects=True,
    )
    return (
        Vec(raw)
        .bitcast(fx.Numeric.from_ir_type(ir.VectorType(result_type).element_type))
        .ir_value()
    )


def _bitcast_i32(value):
    return as_mlir_value(fx.Float32(value).bitcast(fx.Int32).ir_value())


def _bitcast_f32(value):
    return as_mlir_value(fx.Int32(value).bitcast(fx.Float32).ir_value())


def _attn_mask_vec2_imm(rel_i32, neg_inf_i32, thr_x, thr_y, x_ref_i32, y_ref_i32):
    """Causal pair mask: ``rel < thr ? -inf : score``, on the f32 bit patterns."""
    rel = fx.Int32(rel_i32)
    neg_inf = fx.Int32(neg_inf_i32)
    out_x = (rel < fx.Int32(thr_x)).select(neg_inf, fx.Int32(x_ref_i32))
    out_y = (rel < fx.Int32(thr_y)).select(neg_inf, fx.Int32(y_ref_i32))
    return out_x.ir_value(), out_y.ir_value()


def _reduction_pair(v_f32):
    v_i32 = _bitcast_i32(v_f32)
    pair_ty = ir.Type.parse("!llvm.struct<(i32, i32)>")
    swapped = rocdl.permlane32_swap(pair_ty, v_i32, v_i32, False, True)
    lhs_i32 = llvm.extractvalue(T.i32, swapped, [0])
    rhs_i32 = llvm.extractvalue(T.i32, swapped, [1])
    return _bitcast_f32(lhs_i32), _bitcast_f32(rhs_i32)


def _anchor_v_o(traits, v_o):
    """Pin v_o accumulators at the current source position."""
    acc_irs = [as_mlir_value(v_o[dc]) for dc in range_constexpr(traits.D_CHUNKS)]
    ret_ty = ir.Type.parse(
        f"!llvm.struct<({', '.join(['vector<16xf32>'] * traits.D_CHUNKS)})>"
    )
    constraints = ",".join(
        ["=v"] * traits.D_CHUNKS + [str(i) for i in range(traits.D_CHUNKS)]
    )
    ret = llvm.inline_asm(
        ret_ty,
        acc_irs,
        "",
        constraints,
        has_side_effects=True,
    )
    return [
        llvm.extractvalue(acc_irs[dc].type, ret, [dc])
        for dc in range_constexpr(traits.D_CHUNKS)
    ]


def _score_pair_to_lists(v_s):
    s_lo, s_hi = v_s
    return (
        [Vec(s_lo)[r] for r in range_constexpr(16)],
        [Vec(s_hi)[r] for r in range_constexpr(16)],
    )


def _score_lists_to_vecs(v_s_lists):
    s_lo, s_hi = v_s_lists
    return (
        Vec.from_elements([as_mlir_value(v) for v in s_lo], fx.Float32).ir_value(),
        Vec.from_elements([as_mlir_value(v) for v in s_hi], fx.Float32).ir_value(),
    )


def _reduce_score_pair(v_s, initial, reducer, fm_fast):
    s_lo, s_hi = v_s
    acc = initial
    for r in range_constexpr(16):
        acc = reducer(acc, s_lo[r], fm_fast)
    for r in range_constexpr(16):
        acc = reducer(acc, s_hi[r], fm_fast)
    return acc


def _lane_pair_reduce(v, reducer, fm_fast):
    lhs, rhs = _reduction_pair(v)
    return reducer(lhs, rhs, fm_fast)


def _score_pair_max(v_s, neg_inf, fm_fast):
    reducer = lambda a, b, _fm: fx.maxnumf(a, b)
    return _lane_pair_reduce(
        _reduce_score_pair(v_s, neg_inf, reducer, fm_fast), reducer, fm_fast
    )


def _scale_o_accs(v_o, scale_scalar, traits):
    scale_vec = fx.full(16, fx.Float32(scale_scalar), fx.Float32)
    for dc in range_constexpr(traits.D_CHUNKS):
        v_o[dc] = Vec(v_o[dc]) * scale_vec


def _causal_pair_thresholds(kv_vectorized):
    if const_expr(kv_vectorized):
        return [
            (0, 1),
            (2, 3),
            (4, 5),
            (6, 7),
            (16, 17),
            (18, 19),
            (20, 21),
            (22, 23),
        ]
    return [
        (0, 1),
        (2, 3),
        (8, 9),
        (10, 11),
        (16, 17),
        (18, 19),
        (24, 25),
        (26, 27),
    ]


def _apply_dualwave_causal_mask_pair(s_values, rel_i32, neg_inf_i32, pair_thresholds):
    for p in range_constexpr(len(pair_thresholds)):
        thr_x, thr_y = pair_thresholds[p]
        idx_x = p * 2
        idx_y = p * 2 + 1
        x_bits = _bitcast_i32(s_values[idx_x])
        y_bits = _bitcast_i32(s_values[idx_y])
        new_x, new_y = _attn_mask_vec2_imm(
            rel_i32, neg_inf_i32, thr_x, thr_y, x_bits, y_bits
        )
        s_values[idx_x] = _bitcast_f32(new_x)
        s_values[idx_y] = _bitcast_f32(new_y)


def _cu_load(div, idx, cu_atom, cu_v1i32):
    """Load cu_seqlens[idx] into an SGPR. ``idx`` must be wave-uniform."""
    v = fly.copy_atom_call_ssa(
        [cu_v1i32], cu_atom, fx.slice(div, (None, fx.Int32(idx)))
    )
    return fx.Index(
        rocdl.readfirstlane(T.i32, as_mlir_value(Vec(v, (1,), fx.Int32)[0]))
    )


def _make_ws_rsrc(ws_base_i64, byte_offset, nrec_bytes):
    addr_i64 = as_mlir_value(ws_base_i64 + fx.Int64(byte_offset))
    return buffer_ops.create_buffer_resource_from_addr(
        addr_i64, num_records_bytes=as_mlir_value(fx.Int64(nrec_bytes))
    )


def _store_lse(ctx, row, m_scaled, l_row, in_range, is_writer):
    """LSE = m*ln2 + ln(l).

    ``m_scaled`` is the row max already scaled by ``c_logit_scale`` (log2 domain,
    softmax scale folded); the result is a natural log. Dense LSE is [B, H, Sq]
    (per-batch slice), varlen [H, total_q] (per-head), so lse_stride_h is Sq resp.
    total_q. One writer per row; everyone else aims past num_records, which drops
    the store.
    """
    traits = ctx.traits
    if const_expr(traits.VARLEN):
        slice_elems = ctx.lse_stride_h_v
        slice_off = ctx.q_head_idx * slice_elems
        local = ctx.q_tok_base + row
    else:
        slice_elems = traits.NUM_HEADS_Q * ctx.lse_stride_h_v
        slice_off = ctx.batch_idx * slice_elems
        local = ctx.q_head_idx * ctx.lse_stride_h_v + row
    lse_rsrc = _make_ws_rsrc(
        fx.Int64(fx.ptrtoint(fx.get_iter(ctx.LSE))), slice_off * 4, slice_elems * 4
    )
    lse = fx.Float32(m_scaled) * fx.Float32(_LN2) + fx.log(
        fx.Float32(l_row), fastmath=ctx.fm_fast
    )
    off = is_writer.select(in_range.select(local, slice_elems), slice_elems)
    buffer_ops.buffer_store(lse.ir_value(), lse_rsrc, fx.Int32(off).ir_value())


def _buffer_load_128(elem_index, _load_atom_128, q_div, q_load_i32x4_type):
    """128-bit global->register load (buffer_load_dwordx4) from Q."""
    return fly.copy_atom_call_ssa(
        [q_load_i32x4_type],
        _load_atom_128,
        fx.slice(q_div, (None, fx.Int32(elem_index))),
    )


def _buffer_store_128(
    pack_i32_vec, elem_index, _o_store_reg_128, _store_atom_128, o_div
):
    """128-bit register->global store (buffer_store_dwordx4) into O."""
    fx.memref_store_vec(pack_i32_vec, _o_store_reg_128)
    fx.copy(
        _store_atom_128, _o_store_reg_128, fx.slice(o_div, (None, fx.Int32(elem_index)))
    )


@dataclass(frozen=True)
class DualwaveSwpFp8Traits:
    """Pure compile-time tile/layout constants for the gfx950 DUALWAVE_SWP fp8 kernel."""

    BLOCK_M: int
    BLOCK_N: int
    WARP_SIZE: int
    NUM_WAVES: int
    BLOCK_SIZE: int
    ROWS_PER_WAVE: int
    HEAD_DIM: int
    HEAD_DIM_V: int
    D_CHUNK: int
    D_CHUNKS: int
    PV_K_STEPS: int
    NUM_HEADS_Q: int
    NUM_HEADS_KV: int
    GQA_GROUP_SIZE: int
    CAUSAL: bool
    DAZ: bool
    DUALWAVE_SWP_LAZY_RESCALE: bool
    DUALWAVE_SWP_SETPRIO: bool
    DUALWAVE_SWP_ENABLE_STAGGER: bool
    NUM_KV_SPLITS: int
    SPLITK: bool
    VARLEN: bool
    CROSS_SEQLEN: bool
    DEFAULT_STRIDE_Q_N: int
    DEFAULT_STRIDE_KV_N: int
    DEFAULT_STRIDE_V_N: int
    DEFAULT_STRIDE_O_N: int
    QLDS: bool
    K_BAND_CHUNK: tuple[int, ...]
    K_BAND_BASE: tuple[int, ...]
    K_BAND_LINE_STRIDE: tuple[int, ...]
    K_BAND_GLOBAL_D: tuple[int, ...]
    K_WS_BAND: tuple[int, ...]
    K_WS_OFF: tuple[int, ...]
    DMA_BYTES: int
    ELEM_BYTES: int
    OUT_ELEM_BYTES: int
    VEC_KV: int
    LANE_SPLIT_KV: int
    SMEM_K_TILE_ELEMS: int
    NUM_PREFETCH_K: int
    DUALWAVE_SWP_KV_PER_BUFFER: int
    LDS_KV_TOTAL_SIZE: int
    DUALWAVE_SWP_K_BUF_BASE: tuple[int, int]
    VT_BF16_TOTAL: int
    DUALWAVE_SWP_RESCALE_THRESHOLD: float
    SCHED_MFMA_MASK: int
    SCHED_DS_READ_MASK: int
    NEG_INF_F32_BITS: int
    BATCH_INTERLEAVE_GROUP: int = 1
    RETURN_LSE: bool = False
    PAGE_SIZE: int = 32
    ROW_BYTES: int = 256
    NEW_KV: bool = False


def _make_dualwave_swp_fp8_traits(
    num_heads,
    num_kv_heads,
    head_dim,
    rescale_threshold,
    head_dim_v=None,
    block_m=256,
    causal=True,
    daz=True,
    dualwave_swp_lazy_rescale=True,
    dualwave_swp_setprio=True,
    dualwave_swp_enable_stagger=True,
    num_kv_splits=1,
    varlen=False,
    cross_seqlen=False,
    batch_interleave_group=1,
    return_lse=False,
    new_kv=False,
):
    """Build gfx950 DUALWAVE_SWP fp8 compile-time layout traits.

    ``head_dim`` is the QK reduction width (a multiple of 64: the QK MFMA is
    32x32x64) and ``head_dim_v`` the V/output width, tiled in 32-wide D_CHUNKs.
    """
    if head_dim_v is None:
        head_dim_v = head_dim
    if head_dim % 64:
        raise RuntimeError(
            f"fp8 flash attention needs head_dim % 64 == 0, got head_dim={head_dim}"
        )
    # D_CHUNKS == head_dim_v // 32 must land in [2, 6]: below 2 `_anchor_v_o`
    # aborts LLVM, above 6 the high D_CHUNKs come back wrong.
    if head_dim_v % 32 or not 64 <= head_dim_v <= 192:
        raise RuntimeError(
            "fp8 flash attention needs 64 <= head_dim_v <= 192 and head_dim_v % 32 == 0, "
            f"got head_dim_v={head_dim_v} (head_dim={head_dim})"
        )
    block_n = 64
    k_sub_n = 32
    warp_size = 64
    rows_per_wave = 32
    if block_m % rows_per_wave or block_m // rows_per_wave not in (4, 8):
        raise RuntimeError(
            f"fp8 flash attention supports block_m 128 (4 waves) or 256 (8 waves), got {block_m}"
        )
    num_waves = block_m // rows_per_wave
    block_size = num_waves * warp_size

    d_chunk = 32
    d_chunks = head_dim_v // d_chunk
    pv_k_step = 16
    pv_k_steps = k_sub_n // pv_k_step

    gqa_group_size = num_heads // num_kv_heads
    default_stride_q_n = num_heads * head_dim
    default_stride_kv_n = num_kv_heads * head_dim
    default_stride_v_n = num_kv_heads * head_dim_v
    default_stride_o_n = num_heads * head_dim_v

    # fp8: Q/K/V are 1B; O is bf16 (2B). ELEM_BYTES=1 drives the fp8 address math.
    elem_bytes = 1
    out_elem_bytes = 2
    vec_kv = 16 // elem_bytes
    lane_split_kv = 8
    smem_k_pad = 16 // elem_bytes

    rows_per_wave_dma = -(-block_n // num_waves)
    k_band_chunk, k_band_base, k_band_line_stride, k_band_global_d = [], [], [], []
    _off, _cursor = 0, 0
    while _off < head_dim:
        chunk = min(128, head_dim - _off)
        # 1.5x: the paged K DMA's second half-wave writes past the line's rows
        line_stride = rows_per_wave_dma * chunk * 3 // 2 + smem_k_pad
        k_band_chunk.append(chunk)
        k_band_base.append(_cursor)
        k_band_line_stride.append(line_stride)
        k_band_global_d.append(_off)
        _cursor += num_waves * line_stride
        _off += chunk
    smem_k_tile_elems = _cursor
    k_ws_band, k_ws_off = [], []
    for _bi, chunk in enumerate(k_band_chunk):
        for _o in range(0, chunk, 64):
            k_ws_band.append(_bi)
            k_ws_off.append(_o)
    num_prefetch_k = 6
    dualwave_swp_kv_per_buffer = smem_k_tile_elems
    lds_kv_total_size = RING * IMG_TILE_BYTES
    dualwave_swp_k_buf_base = tuple(
        i * dualwave_swp_kv_per_buffer for i in range(num_prefetch_k)
    )

    # The +128 covers the alignment the DMA base is rounded up to.
    eb_bf = 2
    fp8_v_tile_bytes = (block_n // 8) * (head_dim_v // 16) * 128
    vt_bf16_total = num_prefetch_k * (fp8_v_tile_bytes // eb_bf) + 128

    splitk = num_kv_splits > 1

    qlds = False

    lds_bytes = lds_kv_total_size * elem_bytes + vt_bf16_total * eb_bf
    if qlds:
        lds_bytes += block_m * head_dim * elem_bytes
    if lds_bytes > LDS_BYTES_GFX950:
        raise RuntimeError(
            f"fp8 flash attention head_dim={head_dim}/head_dim_v={head_dim_v} at block_m={block_m} "
            f"needs {lds_bytes} B of LDS, over the {LDS_BYTES_GFX950} B gfx950 workgroup limit. "
            "Largest head_dim_v that fits: 192 at head_dim 64/128/192, 160 at 256, 96 at 320; "
            "head_dim 384 and above never fits."
        )

    return DualwaveSwpFp8Traits(
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        WARP_SIZE=warp_size,
        NUM_WAVES=num_waves,
        BLOCK_SIZE=block_size,
        ROWS_PER_WAVE=rows_per_wave,
        HEAD_DIM=head_dim,
        HEAD_DIM_V=head_dim_v,
        D_CHUNK=d_chunk,
        D_CHUNKS=d_chunks,
        PV_K_STEPS=pv_k_steps,
        NUM_HEADS_Q=num_heads,
        NUM_HEADS_KV=num_kv_heads,
        GQA_GROUP_SIZE=gqa_group_size,
        CAUSAL=causal,
        DAZ=bool(daz),
        DUALWAVE_SWP_LAZY_RESCALE=bool(dualwave_swp_lazy_rescale),
        DUALWAVE_SWP_SETPRIO=bool(dualwave_swp_setprio),
        DUALWAVE_SWP_ENABLE_STAGGER=bool(dualwave_swp_enable_stagger),
        NUM_KV_SPLITS=num_kv_splits,
        SPLITK=splitk,
        VARLEN=bool(varlen),
        CROSS_SEQLEN=bool(cross_seqlen),
        DEFAULT_STRIDE_Q_N=default_stride_q_n,
        DEFAULT_STRIDE_KV_N=default_stride_kv_n,
        DEFAULT_STRIDE_V_N=default_stride_v_n,
        DEFAULT_STRIDE_O_N=default_stride_o_n,
        QLDS=bool(qlds),
        K_BAND_CHUNK=tuple(k_band_chunk),
        K_BAND_BASE=tuple(k_band_base),
        K_BAND_LINE_STRIDE=tuple(k_band_line_stride),
        K_BAND_GLOBAL_D=tuple(k_band_global_d),
        K_WS_BAND=tuple(k_ws_band),
        K_WS_OFF=tuple(k_ws_off),
        DMA_BYTES=16,
        ELEM_BYTES=elem_bytes,
        OUT_ELEM_BYTES=out_elem_bytes,
        VEC_KV=vec_kv,
        LANE_SPLIT_KV=lane_split_kv,
        SMEM_K_TILE_ELEMS=smem_k_tile_elems,
        NUM_PREFETCH_K=num_prefetch_k,
        DUALWAVE_SWP_KV_PER_BUFFER=dualwave_swp_kv_per_buffer,
        LDS_KV_TOTAL_SIZE=lds_kv_total_size,
        DUALWAVE_SWP_K_BUF_BASE=dualwave_swp_k_buf_base,
        VT_BF16_TOTAL=vt_bf16_total,
        DUALWAVE_SWP_RESCALE_THRESHOLD=rescale_threshold,
        SCHED_MFMA_MASK=0x008,
        SCHED_DS_READ_MASK=0x100,
        NEG_INF_F32_BITS=0xFF800000,
        BATCH_INTERLEAVE_GROUP=int(batch_interleave_group),
        RETURN_LSE=bool(return_lse),
        NEW_KV=bool(new_kv),
    )


def _init_dualwave_thread_mapping(ctx):
    """Set block/wave/lane/head indices on a dualwave-style context.

    Sets h_idx / q_block_idx / batch_idx / split_idx and the lane decomposition."""
    traits = ctx.traits
    batch_interleave_group = traits.BATCH_INTERLEAVE_GROUP
    if const_expr(batch_interleave_group > 1):
        linear_head_batch = fx.Index(gpu.block_idx.x)
        ctx.h_idx = linear_head_batch % traits.NUM_HEADS_Q
        ctx.batch_idx = (
            fx.Index(gpu.block_idx.z) * batch_interleave_group
            + linear_head_batch // traits.NUM_HEADS_Q
        )
        ctx.q_block_idx = fx.Index(gpu.block_idx.y)
    else:
        ctx.h_idx = fx.Index(gpu.block_idx.x)
        ctx.q_block_idx = fx.Index(gpu.block_idx.y)
    if const_expr(traits.SPLITK):
        ctx.bz_idx = fx.Index(gpu.block_idx.z)
        ctx.batch_idx = ctx.bz_idx // traits.NUM_KV_SPLITS
        ctx.split_idx = ctx.bz_idx % traits.NUM_KV_SPLITS
    elif const_expr(batch_interleave_group > 1):
        ctx.split_idx = None
    else:
        ctx.batch_idx = fx.Index(gpu.block_idx.z)
        ctx.split_idx = None
    ctx.tid = fx.Index(gpu.thread_idx.x)

    ctx.wave_id = ctx.tid // traits.WARP_SIZE
    ctx.lane = ctx.tid % traits.WARP_SIZE
    ctx.lane_mod_32 = ctx.lane % 32
    ctx.lane_div_32 = ctx.lane // 32

    _tid_i32 = fx.Int32(ctx.tid)
    _wave_id_uni_i32 = rocdl.readfirstlane(
        T.i32,
        (_tid_i32 // fx.Int32(traits.WARP_SIZE)).ir_value(),
    )
    # Two stagger groups, whatever the wave count.
    ctx.stagger_i32 = (
        fx.Int32(_wave_id_uni_i32) // fx.Int32(traits.NUM_WAVES // 2)
    ).ir_value()
    ctx.wave_id_uni = fx.Index(_wave_id_uni_i32)

    ctx.wave_q_offset = ctx.wave_id * traits.ROWS_PER_WAVE
    ctx.q_start = ctx.q_block_idx * traits.BLOCK_M

    ctx.h_kv_idx = ctx.h_idx % traits.NUM_HEADS_KV
    ctx.group_id = ctx.h_idx // traits.NUM_HEADS_KV
    ctx.q_head_idx = ctx.h_kv_idx * traits.GQA_GROUP_SIZE + ctx.group_id
    ctx.kv_head_idx = ctx.h_kv_idx


def _init_dualwave_q_row(ctx):
    """Set q_row / q_row_i32 / q_start_pos_i32 on a dualwave-style context."""
    traits = ctx.traits
    ctx.q_row_in_block = ctx.wave_q_offset + ctx.lane_mod_32
    ctx.q_start_pos_i32 = fx.Int32(ctx.q_start + ctx.wave_id_uni * traits.ROWS_PER_WAVE)
    ctx.q_row = ctx.q_start + ctx.q_row_in_block
    ctx.q_row_i32 = fx.Int32(ctx.q_row)


class DualwaveFp8KernelContext:
    """Shared per-kernel state for the gfx950 dualwave fp8 attention helpers.

    Raw fp8 Q/K/V
    (i8 buffer views), per-tensor Q/K/V descale scalars applied to the fp32 logits,
    and a bf16 ``vt`` LDS scratch for HIPREC PV."""

    def __init__(
        self,
        traits_or_ctx,
        Q=None,
        KV=None,
        BlockTable=None,
        O=None,
        Workspace=None,
        CuSeqQ=None,
        SeqLensKv=None,
        QDescale=None,
        KDescale=None,
        VDescale=None,
        LSE=None,
        seq_len=None,
        bt_stride=None,
        stride_q_n=None,
        page_stride=None,
        softmax_scale=None,
        lse_stride_h=None,
        KNew=None,
        VImg=None,
        stride_kn=None,
    ):
        if isinstance(traits_or_ctx, DualwaveFp8KernelContext):
            self.__dict__.update(traits_or_ctx.__dict__)
            self.ctx_ref = getattr(traits_or_ctx, "ctx_ref", traits_or_ctx)
            return
        self.ctx_ref = self
        self.traits = traits_or_ctx
        self.Q = Q
        self.KV = KV
        self.BlockTable = BlockTable
        self.O = O
        self.Workspace = Workspace
        self.CuSeqQ = CuSeqQ
        self.SeqLensKv = SeqLensKv
        self.QDescale = QDescale
        self.KDescale = KDescale
        self.VDescale = VDescale
        self.LSE = LSE
        self.seq_len = seq_len
        self.bt_stride = bt_stride
        self.stride_q_n = stride_q_n
        self.page_stride = page_stride
        self.softmax_scale = softmax_scale
        self.lse_stride_h = lse_stride_h
        self.KNew = KNew
        self.VImg = VImg
        self.stride_kn = stride_kn

    def init_types_and_constants(self):
        traits = self.traits
        self.elem_dtype = fx.Float8E4M3FN
        self.fm_fast = fx.arith.FastMathFlags.fast
        self.v4i32_type = Vec.make_type(4, fx.Int32)
        self.v16f32_type = Vec.make_type(16, fx.Float32)
        self.v2i32_type = Vec.make_type(2, fx.Int32)
        self.NUM_DMA_K = len(traits.K_BAND_CHUNK)
        self.c_neg_inf = fx.Float32(float("-inf"))
        self.c_neg_floor = fx.Float32(-3.0e38)
        self.c_zero_f = fx.Float32(0.0)
        self.c_rescale_thr_f = fx.Float32(traits.DUALWAVE_SWP_RESCALE_THRESHOLD)
        self.c_zero_v16f32 = fx.full(16, 0.0, fx.Float32)

    def init_runtime_indices(self):
        traits = self.traits
        self.seq_len_v = fx.Index(self.seq_len)
        if const_expr(traits.RETURN_LSE):
            self.lse_stride_h_v = fx.Index(self.lse_stride_h)
        self.stride_q_n_v = fx.Index(self.stride_q_n)
        self.stride_o_n_v = self.stride_q_n_v

    def init_causal_lpt_order(self):
        """Issue causal q-blocks longest-first by reversing the q-block grid axis.

        Causal work per q-block grows with the block index and workgroups dispatch in
        flattened-id order, so the natural order issues the heaviest block last and the
        makespan carries its tail. Must run after init_thread_mapping and before
        init_sequence_lengths / init_tile_bounds / init_q_row read q_start.
        """
        traits = self.traits
        num_q_blocks = (self.seq_len_v + traits.BLOCK_M - 1) // traits.BLOCK_M
        if const_expr(traits.NUM_HEADS_KV == 1):
            # Workgroups go to the 8 XCDs round-robin by linear id; regroup the (head, q-block) grid so that the 8
            # heads of a q-block (which read the same K/V) land on one XCD and share its L2.
            nq = fx.Int32(num_q_blocks)
            lin = fx.Int32(self.h_idx) + fx.Int32(self.q_block_idx) * traits.NUM_HEADS_Q
            grp = lin // (8 * traits.NUM_HEADS_Q)
            r = lin % (8 * traits.NUM_HEADS_Q)
            left = nq - grp * 8
            width = (left < fx.Int32(8)).select(left, fx.Int32(8))
            # XCD = r % 8, so without a rotation every (sequence, split) puts its q-block nq-1-k on XCD k: the low
            # q-blocks (the only ones short sequences fill) pile onto a few XCDs. Rotate the q-block <-> XCD pairing
            # per grid z (sequence x split) so ragged batches spread over all 8 XCDs (heads of a q-block still
            # share one XCD).
            bz = fx.Int32(fx.Index(gpu.block_idx.z))
            rot = (bz * 3 + bz // 8) % 8
            self.q_block_idx = fx.Index(grp * 8 + (r % width + rot) % width)
            self.h_idx = fx.Index(r // width)
            self.q_head_idx = self.h_idx
        self.q_block_idx = num_q_blocks - 1 - self.q_block_idx
        self.q_start = self.q_block_idx * traits.BLOCK_M

    def init_lds(self, shared_storage):
        lds = fx.SharedAllocator().allocate(shared_storage).peek()
        self.lds = lds
        self.lds_vf8_base = fx.Index(fx.ptrtoint(lds.vf8.ptr))
        self.lds_kimg_base = fx.Index(fx.ptrtoint(lds.kimg.ptr))
        self.lds_vimg_base = fx.Index(fx.ptrtoint(lds.vimg.ptr))

    def init_thread_mapping(self):
        _init_dualwave_thread_mapping(self)

    def init_dma_thread_offsets(self):
        # Emitted after descriptors/atoms (matching the original schedule) so the
        # d_bucket ``v_and`` lands at the same ISA position.
        traits = self.traits
        self.lane_in_warp = self.tid % traits.WARP_SIZE
        self.n_in_warp = self.lane_in_warp // traits.LANE_SPLIT_KV
        self.d_bucket = self.lane_in_warp % traits.LANE_SPLIT_KV

    def init_sequence_lengths(self):
        traits = self.traits
        _cuq_div = fx.logical_divide(
            fx.rocdl.make_buffer_tensor(self.CuSeqQ), fx.make_layout(1, 1)
        )
        _kvl_div = fx.logical_divide(
            fx.rocdl.make_buffer_tensor(self.SeqLensKv), fx.make_layout(1, 1)
        )
        _cu_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
        _cu_v1i32 = Vec.make_type(1, fx.Int32)
        self.q_tok_base = _cu_load(_cuq_div, self.batch_idx, _cu_atom, _cu_v1i32)
        self.q_tok_end = _cu_load(_cuq_div, self.batch_idx + 1, _cu_atom, _cu_v1i32)
        self.seqlen_kv_v = _cu_load(_kvl_div, self.batch_idx, _cu_atom, _cu_v1i32)
        self.seqlen_q_v = self.q_tok_end - self.q_tok_base
        self.seqlen_kv_i32 = fx.Int32(self.seqlen_kv_v)
        self.delta_i32 = fx.Int32(self.seqlen_kv_i32 - fx.Int32(self.seqlen_q_v))
        # cache rows at or past this position read zeros (with bf16 new K/V the cache serves the prefix only)
        self.kv_limit_i32 = (
            self.delta_i32 if const_expr(traits.NEW_KV) else self.seqlen_kv_i32
        )
        self.q_gmem_elem_offset = (
            self.q_tok_base + self.q_start
        ) * self.stride_q_n_v + self.q_head_idx * traits.HEAD_DIM

    def init_descriptors(self):
        traits = self.traits
        q_nrec_bytes = as_mlir_value(self.q_tok_end * self.stride_q_n_v * 2)
        o_nrec_bytes = as_mlir_value(
            self.q_tok_end * self.stride_o_n_v * traits.OUT_ELEM_BYTES
        )

        def _make_buf_div(tensor, nrec_bytes):
            # byte-addressed view of the bf16 queries
            bt = fx.rocdl.make_buffer_tensor(tensor, num_records_bytes=nrec_bytes)
            it = fx.get_iter(bt)
            i8_ptr_ty = fx.PointerType.get(
                elem_ty=fx.Int8.ir_type,
                address_space=fx.PointerType(it.type).address_space,
                alignment=fx.PointerType(it.type).alignment,
            )
            bt = fx.Tensor(
                fx.make_view(fx.recast_iter(i8_ptr_ty, it), fx.get_layout(bt))
            )
            return fx.logical_divide(bt, fx.make_layout(1, 1))

        self.q_div = _make_buf_div(self.Q, q_nrec_bytes)
        self.o_div = fx.logical_divide(
            fx.rocdl.make_buffer_tensor(self.O, num_records_bytes=o_nrec_bytes),
            fx.make_layout(1, 1),
        )
        # K/V pages sit anywhere in a cache past a buffer descriptor's 4 GiB reach,
        # so their DMA takes 64-bit addresses; the page table goes through SMEM.
        self.kv_base_i64 = fx.Int64(fx.ptrtoint(fx.get_iter(self.KV)))
        self.page_stride_i64 = fx.Int64(fx.Int32(self.page_stride))
        self.bt_base_i64 = fx.Int64(fx.ptrtoint(fx.get_iter(self.BlockTable)))
        self.bt_row_i32 = fx.Int32(self.batch_idx) * fx.Int32(self.bt_stride)

    def load_pages4(self, first_page):
        """Page ids ``first_page .. first_page + 3`` (a multiple of 4) of this sequence: one constant-space s_load (an
        s_buffer_load would make LLVM wait for the in-flight DMAs). A quad past the sequence's last page reads the
        last page's quad instead (the rows past the end read zeros anyway), so the look-ahead stays within the
        sequence's pages rounded up to 4 and never runs off the block table."""
        last = (self.seqlen_kv_i32 - 1) // self.traits.PAGE_SIZE
        last = (last > fx.Int32(0)).select(last, fx.Int32(0)) & fx.Int32(-4)
        idx = fx.Int32(first_page)
        idx = (idx < last).select(idx, last)
        byte_off = (self.bt_row_i32 + idx) * 4
        addr = self.bt_base_i64 + fx.Int64(byte_off)
        p = llvm.IntToPtrOp(ir.Type.parse("!llvm.ptr<4>"), as_mlir_value(addr)).result
        v = llvm.LoadOp(T.vec(4, T.i32), p, alignment=16, invariant=True).result
        return [fx.Int32(Vec(v)[i]) for i in range_constexpr(4)]

    def page_base(self, page_i32):
        return self.kv_base_i64 + fx.Int64(page_i32) * self.page_stride_i64

    def init_atoms_and_lds_ptrs(self):
        traits = self.traits
        self.load_atom_128 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Int32)
        self.load_atom_64 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.Int32)
        self.store_atom_64 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.Int32)
        self.store_atom_128 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Int32)
        self.dma_atom = fx.make_copy_atom(fx.rocdl.BufferCopyLDS128b(), 128)
        self.o_store_reg = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)
        self.o_store_reg_128 = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
        # fp8 global->LDS DMA uses i8 destination typing; K/V LDS reads are byte-addressed.
        self.lds_ptr_ty = fx.PointerType.get(fx.Int8.ir_type, 2, traits.DMA_BYTES)

    def init_descale(self):
        def _load_scale_scalar(tensor):
            _div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(tensor), fx.make_layout(1, 1)
            )
            _atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
            _v = fly.copy_atom_call_ssa(
                [Vec.make_type(1, fx.Float32)],
                _atom,
                fx.slice(_div, (None, fx.Int32(0))),
            )
            return Vec(_v, (1,), fx.Float32)[0]

        c_log2e_f = fx.Float32(_LOG2E)
        c_sm_scale_log2e = self.softmax_scale * c_log2e_f
        _kd = _load_scale_scalar(self.KDescale)
        self.vd_fp8 = _load_scale_scalar(self.VDescale)
        # K enters the MFMA as its raw e4m3 value (exact in bf16): k descale * softmax scale
        # multiplies the fp32 logits.
        self.c_logit_scale = c_sm_scale_log2e * _kd
        self.kd_fp8 = _kd
        # bf16 new K/V enter unscaled
        self.c_logit_scale_new = c_sm_scale_log2e

    def init_tile_bounds(self):
        traits = self.traits
        kv_tile_size = traits.BLOCK_N
        num_kv_tiles = (self.seqlen_kv_v + kv_tile_size - 1) // kv_tile_size
        if const_expr(traits.CAUSAL):
            causal_end_raw_i32 = (
                fx.Int32(self.q_start + traits.BLOCK_M) + self.delta_i32
            )
            causal_end_i32 = fx.Int32(
                (causal_end_raw_i32 > fx.Int32(0)).select(
                    causal_end_raw_i32, fx.Int32(0)
                )
            )
            causal_num_tiles = (
                fx.Index(causal_end_i32) + kv_tile_size - 1
            ) // kv_tile_size
            max_num_tiles = (causal_num_tiles < num_kv_tiles).select(
                causal_num_tiles, num_kv_tiles
            )
        else:
            causal_end_raw_i32 = None
            max_num_tiles = num_kv_tiles
        # Pipeline needs an EVEN tile count >= 4; extra tiles read 0 (num_records) and are masked.
        max_num_tiles = ((max_num_tiles + 1) // 2) * 2
        max_num_tiles = (max_num_tiles < 4).select(4, max_num_tiles)
        self.max_num_tiles = max_num_tiles
        if const_expr(traits.SPLITK):
            chunk = (
                (
                    (max_num_tiles + (traits.NUM_KV_SPLITS - 1)) // traits.NUM_KV_SPLITS
                    + 1
                )
                // 2
                * 2
            )
            chunk = (chunk < 6).select(6, chunk)
            split_t0 = self.split_idx * chunk
            split_t_end = split_t0 + chunk
            split_t_end = (split_t_end < max_num_tiles).select(
                split_t_end, max_num_tiles
            )
            split_t_end = (max_num_tiles - split_t_end < 4).select(
                max_num_tiles, split_t_end
            )
            self.split_nonempty = split_t0 + 4 <= max_num_tiles
        else:
            split_t0 = 0
            split_t_end = max_num_tiles
            self.split_nonempty = None

        if const_expr(True):
            active = None
            if const_expr(traits.VARLEN):
                active = self.q_start < self.seqlen_q_v
            if const_expr(traits.CAUSAL and traits.CROSS_SEQLEN):
                in_mask = causal_end_raw_i32 > fx.Int32(0)
                active = in_mask if active is None else (active & in_mask)
            split_t_end = active.select(split_t_end, split_t0)

        self.split_t0 = split_t0
        self.split_t_end = split_t_end

    def init_tile_bounds_new(self):
        """Tile ranges with bf16 new K/V: the prefix tiles (cache positions 64 t, t < Tp) and the new-token tiles
        (new-token indices 64 u, u < Tn: the causal block of this q-block), each rounded up to an even count, as
        one index space c = t | Tp + u that split-K cuts into even, even-aligned ranges; every part of a split is
        then a whole number of tile pairs and never runs into another split's tiles."""
        traits = self.traits
        bn = traits.BLOCK_N
        prefix = self.delta_i32
        tp = (prefix + (bn - 1)) // bn
        tp = (tp + 1) // 2 * 2
        n_q = fx.Int32(self.seqlen_q_v)
        q_end = fx.Int32(self.q_start + traits.BLOCK_M)
        q_end = (q_end < n_q).select(q_end, n_q)
        tn = (q_end + (bn - 1)) // bn
        tn = (tn + 1) // 2 * 2
        total = tp + tn
        # as in init_tile_bounds, a split starting within 4 tiles of the end (of at least 4) is empty: its tiles went
        # to the previous split (the epilogue's store_empty_split reads the same bound)
        total4 = (total < fx.Int32(4)).select(fx.Int32(4), total)
        if const_expr(traits.SPLITK):
            chunk = (total + (traits.NUM_KV_SPLITS - 1)) // traits.NUM_KV_SPLITS
            chunk = (chunk + 1) // 2 * 2
            chunk = (chunk < fx.Int32(6)).select(fx.Int32(6), chunk)
            c0 = fx.Int32(self.split_idx) * chunk
            c1 = c0 + chunk
            c1 = (c1 < total).select(c1, total)
            c1 = (total - c1 < fx.Int32(4)).select(total, c1)
            empty = total4 < c0 + 4
            c1 = empty.select(c0, c1)
        else:
            c0 = fx.Int32(0)
            c1 = total
        active = fx.Int32(self.q_start) < n_q
        c1 = active.select(c1, c0)
        self.max_num_tiles = fx.Index(total4)
        self.split_t0 = fx.Index(c0)
        self.split_nonempty = None
        p1_end = (c1 < tp).select(c1, tp)
        self.ph1_t0 = c0
        self.ph1_t1 = (p1_end > c0).select(p1_end, c0)
        u0 = (c0 > tp).select(c0, tp) - tp
        u1 = c1 - tp
        self.ph2_u0 = u0
        self.ph2_u1 = (u1 > u0).select(u1, u0)

    def init_workspace_io(self):
        if const_expr(self.traits.SPLITK):
            self.ws_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(self.Workspace), fx.make_layout(1, 1)
            )
            self.ws_store_atom_32 = fx.make_copy_atom(
                fx.rocdl.BufferCopy32b(), fx.Int32
            )
            self.ws_store_reg_32 = fx.make_rmem_tensor(fx.make_layout(1, 1), fx.Int32)
            self.ws_store_reg_128 = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)

    def ws_store_f32(self, f32_val, elem_index):
        pack = Vec.from_elements([f32_val], fx.Float32).bitcast(fx.Int32)
        fx.memref_store_vec(pack, self.ws_store_reg_32)
        fx.copy(
            self.ws_store_atom_32,
            self.ws_store_reg_32,
            fx.slice(self.ws_div, (None, fx.Int32(elem_index))),
        )

    def ws_store_quad_i32(self, dwords, elem_index):
        pack = Vec.from_elements(dwords, fx.Int32)
        fx.memref_store_vec(pack, self.ws_store_reg_128)
        fx.copy(
            self.store_atom_128,
            self.ws_store_reg_128,
            fx.slice(self.ws_div, (None, fx.Int32(elem_index))),
        )

    def init_q_row(self):
        _init_dualwave_q_row(self)

    def buffer_load_128(self, elem_index):
        return _buffer_load_128(
            elem_index, self.load_atom_128, self.q_div, self.v4i32_type
        )

    def buffer_store_128(self, pack_i32_vec, elem_index):
        _buffer_store_128(
            pack_i32_vec,
            elem_index,
            self.o_store_reg_128,
            self.store_atom_128,
            self.o_div,
        )

    def global_idx_q(self, token_idx, col):
        return (
            (self.q_tok_base + token_idx) * self.stride_q_n_v
            + self.q_head_idx * self.traits.HEAD_DIM
            + col
        )

    def global_idx_o(self, token_idx, col):
        """Element index into O, which is HEAD_DIM_V wide (not HEAD_DIM)."""
        return (
            (self.q_tok_base + token_idx) * self.stride_o_n_v
            + self.q_head_idx * self.traits.HEAD_DIM_V
            + col
        )
