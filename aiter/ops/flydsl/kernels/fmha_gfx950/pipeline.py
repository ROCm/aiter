# SPDX-License-Identifier: MIT
# Copyright (c) 2025 FlyDSL Project Contributors
# Modifications Copyright (C) 2026 Advanced Micro Devices, Inc.

"""Per-block forward pass: shared primitives, traits, and the kernel context."""

import math
from dataclasses import dataclass

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import fly, llvm
from flydsl.expr import as_ir_value as as_mlir_value
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.fmha_gfx950.operand_layouts import (
    probability_mask_columns,
)

from ..kernels_common import LOG2E as _LOG2E

_LN2 = 1.0 / _LOG2E

# log2 of e4m3's largest finite value, 448.
_P_HEADROOM_LOG2 = 8.807354922057604


LDS_BYTES_GFX950 = 160 * 1024


# Default q-block height for the eight-wave configuration.
DUALWAVE_SWP_BLOCK_M = 256


def _round_up_16(n):
    return -(-n // 16) * 16


def _waitcnt_vm_n(n):
    """Emit s_waitcnt vmcnt(n) only."""
    rocdl.s_waitcnt(vmcnt=n)


def _s_setprio(val):
    rocdl.s_setprio(val)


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
    # No stable dual-output lane-swap API at FlyDSL 0.5.0; fx.gpu.shuffle_xor is not
    # one-for-one (single result, different lowering).
    swapped = rocdl.permlane32_swap(pair_ty, v_i32, v_i32, False, True)
    lhs_i32 = llvm.extractvalue(T.i32, swapped, [0])
    rhs_i32 = llvm.extractvalue(T.i32, swapped, [1])
    return _bitcast_f32(lhs_i32), _bitcast_f32(rhs_i32)


def _anchor_scalar_f32(x):
    """Pin a scalar f32 at the current source position (no-op asm)."""
    x_ir = as_mlir_value(x)
    return llvm.inline_asm(
        x_ir.type,
        [x_ir],
        "",
        "=v,0",
        has_side_effects=True,
    )


def _anchor_i32x8(v):
    """Pin a packed i32 vector operand at the current source position (no-op asm; no stable scheduling anchor)."""
    v_ir = as_mlir_value(v)
    return llvm.inline_asm(v_ir.type, [v_ir], "", "=v,0", has_side_effects=True)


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


def _score_pair_sum(v_s, zero_f, fm_fast):
    s_lo, s_hi = _score_lists_to_vecs(v_s)
    tile = Vec(s_lo) + Vec(s_hi)
    reducer = lambda a, b, _fm: a + b
    return _lane_pair_reduce(
        tile.reduce("add", init_val=zero_f, fastmath=fm_fast), reducer, fm_fast
    )


def _scale_sub_score_pair(v_s, row_max_raw, scale, zero_f, fm_fast, bias=None):
    """Fused softmax-scale + row-max subtraction.

    Returns ``scale * (v_s - row_max_raw) + bias`` per element via a single FMA
    (``fma(s, scale, bias - scale*row_max_raw)``), so the fp8 QK MMA can emit raw
    (un-scaled) logits and reduce_max can run in the raw domain (scale > 0 is
    order-preserving). Positive scaling preserves score order and keeps masked
    ``-inf`` lanes at ``-inf``.

    ``bias`` lands in the FMA's addend, so a caller needing ``exp2`` to produce
    ``2**bias * P`` pays nothing -- see ``DualwaveFp8SoftmaxHelper.sub_m``.
    """
    s_lo, s_hi = v_s
    neg_scaled_max = zero_f - scale * row_max_raw
    if bias is not None:
        # exp2 lands on 2**bias * P instead of P, at no extra instruction: the
        # FMA's addend absorbs it.
        neg_scaled_max = neg_scaled_max + bias
    scale_v = fx.full(16, fx.Float32(scale), fx.Float32)
    nsm_v = fx.full(16, fx.Float32(neg_scaled_max), fx.Float32)
    lo = fx.fma(Vec(s_lo), scale_v, nsm_v, fastmath=fm_fast)
    hi = fx.fma(Vec(s_hi), scale_v, nsm_v, fastmath=fm_fast)
    return as_mlir_value(lo), as_mlir_value(hi)


def _exp2_score_slice(v_s, start):
    if const_expr(start == 0):
        s_lo = [Vec(v_s[0])[r] for r in range_constexpr(16)]
        lo_partial = []
        for r in range_constexpr(16):
            lo_partial.append(fx.math.exp2(fx.Float32(s_lo[r]), fastmath="afn"))
        return Vec.from_elements(lo_partial, fx.Float32).ir_value(), v_s[1]

    lo_partial = [Vec(v_s[0])[r] for r in range_constexpr(16)]
    hi_full = []
    for r in range_constexpr(16):
        hi_full.append(fx.math.exp2(fx.Float32(Vec(v_s[1])[r]), fastmath="afn"))
    return lo_partial, hi_full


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


def _load_elem(div, idx, atom, vec_ty):
    """One buffer_load of element ``idx`` of a (1, N)-divided buffer tensor, returned as an SSA vector.

    Raw fly op: fx.copy needs an rmem destination tensor and a memref_load_vec back out of it; FlyDSL 0.5.0 has no
    stable copy that yields the loaded value directly. All scalar global loads in this pipeline go through here.
    """
    return fly.copy_atom_call_ssa([vec_ty], atom, fx.slice(div, (None, fx.Int32(idx))))


def _load_scalar_f32(tensor, idx=0):
    """Load tensor[idx] (fp32) through a one-element buffer descriptor view."""
    div = fx.logical_divide(fx.rocdl.make_buffer_tensor(tensor), fx.make_layout(1, 1))
    atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Float32)
    return Vec(
        _load_elem(div, idx, atom, Vec.make_type(1, fx.Float32)), (1,), fx.Float32
    )[0]


def _cu_load(div, idx, cu_atom, cu_v1i32):
    """Load cu_seqlens[idx] into an SGPR. ``idx`` must be wave-uniform."""
    v = _load_elem(div, idx, cu_atom, cu_v1i32)
    return fx.Index(
        rocdl.readfirstlane(T.i32, as_mlir_value(Vec(v, (1,), fx.Int32)[0]))
    )


def _make_page_view(base_iter, page_id, page_byte_stride, page_nrec_bytes, page_layout):
    """Byte-indexed descriptor bounded to one KV page, not its neighbour."""
    base_i64 = fx.Int64(fx.ptrtoint(base_iter))
    off_i64 = fx.Int64(page_id * page_byte_stride)
    base_ty = fx.PointerType(base_iter.type)
    byte_ptr_ty = fx.PointerType.get(
        elem_ty=fx.Int8.ir_type,
        address_space=base_ty.address_space,
        alignment=base_ty.alignment,
    )
    # fx.add_offset on an existing buffer descriptor truncates the offset to i32 and
    # keeps the original resource, which would reintroduce the int32 page-offset overflow
    # and lose the page-local bound. Shift the global pointer in i64 before building a
    # fresh descriptor with an explicit num_records instead.
    shifted = fx.inttoptr(byte_ptr_ty, base_i64 + off_i64)
    buf_ptr = fx.rocdl.make_buffer_ptr(shifted, num_records_bytes=page_nrec_bytes)
    return fx.logical_divide(fx.make_view(buf_ptr, page_layout), fx.make_layout(1, 1))


# Split-K workspace row for (token, split, q head): HEAD_DIM_V // 2 dwords of 16-bit O pairs, then m, l and two
# pad dwords that keep every row 16-byte aligned for the 128-bit stores. Rows run token-major ([total_q][splits][Hq]),
# so a row's address needs the token (cu_seqlens_q[b] + r), never max_seqlen_q or total_q: the shape of a captured
# graph's workspace is fixed by total_q alone.
SPLITK_WS_ML_PAD = 4


def _splitk_ws_row_dwords(head_dim_v):
    return head_dim_v // 2 + SPLITK_WS_ML_PAD


def _make_ws_rsrc(ws_base_i64, byte_offset, nrec_bytes):
    addr_i64 = as_mlir_value(ws_base_i64 + fx.Int64(byte_offset))
    return buffer_ops.create_buffer_resource_from_addr(
        addr_i64, num_records_bytes=as_mlir_value(fx.Int64(nrec_bytes))
    )


def _p_headroom_log2(traits):
    """Exponent bias `sub_m` folds into P, so l_row carries a 2**this factor."""
    h = _P_HEADROOM_LOG2
    if traits.DUALWAVE_SWP_LAZY_RESCALE:
        h -= traits.DUALWAVE_SWP_RESCALE_THRESHOLD
    return max(0.0, h)


def _store_lse(ctx, row, m_scaled, l_row, in_range, is_writer):
    """LSE = m*ln2 + ln(l) - headroom*ln2, undoing the P headroom l_row carries.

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
    lse = (
        fx.Float32(m_scaled) * fx.Float32(_LN2)
        + fx.log(fx.Float32(l_row), fastmath=ctx.fm_fast)
        + fx.Float32(-_p_headroom_log2(traits) * _LN2)
    )
    off = is_writer.select(in_range.select(local, slice_elems), slice_elems)
    buffer_ops.buffer_store(lse.ir_value(), lse_rsrc, fx.Int32(off).ir_value())


def _buffer_load_128(elem_index, _load_atom_128, q_div, q_load_i32x4_type):
    """128-bit global->register load (buffer_load_dwordx4) from Q."""
    return _load_elem(q_div, elem_index, _load_atom_128, q_load_i32x4_type)


def _buffer_load_lds_128(
    src_div, lds_byte_addr, src_elem, soffset_elems, _dma_atom, _lds_ptr_ty
):
    """128-bit global->LDS DMA; `src_elem` is voffset, `soffset_elems` is scaled by the atom."""
    lds_ptr = fx.inttoptr(_lds_ptr_ty, fx.Int32(lds_byte_addr))
    dst = fx.make_view(lds_ptr, fx.make_layout(1, 1))
    src = fx.slice(src_div, (None, fx.Int32(src_elem)))
    fx.copy(_dma_atom, src, dst, soffset=fx.Int32(soffset_elems))


def _buffer_store_128(
    pack_i32_vec, elem_index, _o_store_reg_128, _store_atom_128, o_div
):
    """128-bit register->global store (buffer_store_dwordx4) into O."""
    fx.memref_store_vec(pack_i32_vec, _o_store_reg_128)
    fx.copy(
        _store_atom_128, _o_store_reg_128, fx.slice(o_div, (None, fx.Int32(elem_index)))
    )


@flyc.jit
def _stagger_extra_barrier_if_one(stagger_i32):
    """Emit `sched_barrier(0); s_barrier;` only when stagger == 1."""
    if fx.Int32(stagger_i32) != 0:
        rocdl.sched_barrier(0)
        fx.gpu.barrier()


@dataclass(frozen=True)
class _LdsViews:
    """Peeked LDS arrays; ``o_lo``/``o_hi`` (bn64's O stage halves, overlaying kv/vt) and ``bt`` (paged default
    body) may be absent."""

    kv: object
    vt: object
    q: object
    bt: object = None
    o_lo: object = None
    o_hi: object = None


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
    K_STRIPES: int
    K_BAND_GLOBAL_D: tuple[int, ...]
    K_WS_BAND: tuple[int, ...]
    K_WS_OFF: tuple[int, ...]
    DMA_BYTES: int
    ELEM_BYTES: int
    OUT_ELEM_BYTES: int
    VEC_KV: int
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
    PAGED: bool = False
    K_SHUFFLED: bool = False
    V_SHUFFLED: bool = False
    OUT_F16: bool = False
    PAGED_BT_LDS_SIZE: int = 2048
    BODY_VARIANT: str = "default"
    GQA_PACK_M: bool = False
    # conventional_bn64 compact grid: cu_seqlens_q chunks the sequence scan loads, rank-major slot order.
    BATCH_CHUNKS: int = 1
    INTERLEAVED: bool = False
    # Group XCD_GROUP adjacent slots (all KV heads) per XCD visit; 0 = hardware order (A/B prototype).
    XCD_GROUP: int = 0
    # Per-tile split count from the batch's tile cost (unified_attention_kernels._split_tile_s); grid y is a host
    # upper bound. Off: every tile runs the host's kv_splits_rt.
    SPLIT_TILE: bool = False
    SPLIT_TILE_F: float = 0.0
    SPLIT_TILE_TMIN: int = 0
    SPLIT_TILE_TMAX: int = 0
    SPLIT_TILE_BIAS: float = 0.0
    # O stored through an LDS stage as 1 KB contiguous pieces (op_epilog.store_final_o).
    O_STAGED: bool = False
    # Non-temporal O stores.
    O_STORE_NT: bool = False
    # Bytes of bn64's staged O tile (bf16/f16 rows of all waves), the union arm overlaying kv+vt; 0 otherwise.
    O_STAGE_BYTES: int = 0
    # Paged linear K/V element strides (page, token, head). KV_STRIDED is False for the dense
    # [pages, BLOCK_N, kv_heads, head_dim] layout, whose codegen it leaves unchanged.
    KV_STRIDED: bool = False
    KV_PAGE_STRIDE: int = 0
    KV_TOKEN_STRIDE: int = 0
    # Cache page size; below BLOCK_N a tile spans KV_SUBPAGES pages (conventional_bn64 linear only).
    KV_PAGE_SIZE: int = 64
    KV_SUBPAGES: int = 1
    KV_HEAD_STRIDE: int = 0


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
    paged=False,
    kv_cache_layout="linear",
    out_dtype="bf16",
    body_variant="default",
    gqa_pack_m=False,
    batch_chunks=1,
    interleaved=False,
    xcd_remap=0,
    split_tile=None,
    o_staged=None,
    o_store_nt=None,
    kv_strides=None,
    kv_page_size=None,
):
    """Build gfx950 DUALWAVE_SWP fp8 compile-time layout traits.

    ``head_dim`` is the QK reduction width (a multiple of 64: the QK MFMA is
    32x32x64) and ``head_dim_v`` the V/output width, tiled in 32-wide D_CHUNKs.
    ``kv_strides`` (paged linear only) is the (page, token, head) element stride
    of K and V; None is the dense [pages, page_size, kv_heads, head_dim] layout.
    ``kv_page_size`` (default BLOCK_N = 64) is the cache's tokens per page; 16 and 32
    are conventional_bn64 linear only and address K/V through one pool-wide
    descriptor, so the caller keeps each pool under 2**31 bytes.
    """
    if body_variant not in ("default", "conventional_bn64"):
        raise RuntimeError(f"unsupported body_variant={body_variant!r}")
    if body_variant == "conventional_bn64":
        if not paged:
            raise RuntimeError("conventional_bn64 requires paged=True")
        if num_kv_splits != 1 and (not gqa_pack_m or out_dtype != "bf16"):
            # The split partials and op_combine use the packed row map and bf16 output.
            raise RuntimeError(
                "conventional_bn64 split-KV needs gqa_pack_m and bf16 output"
            )
        block_m = 128
        dualwave_swp_enable_stagger = False
        if int(batch_chunks) < 1:
            raise RuntimeError(f"batch_chunks must be >= 1, got {batch_chunks}")
    elif int(batch_chunks) != 1 or interleaved or int(xcd_remap) or split_tile:
        raise RuntimeError(
            "batch_chunks/interleaved/xcd_remap/split_tile apply to conventional_bn64 only"
        )
    # The staged O epilogue writes 4 packed rows (1 KB) per store, contiguous in O only when the group is a
    # multiple of 4, and borrows the kv+vt region (4 waves x 8 KB).
    o_staged_ok = (
        body_variant == "conventional_bn64"
        and gqa_pack_m
        and (num_heads // num_kv_heads) % 4 == 0
    )
    if o_staged is None:
        o_staged = o_staged_ok
    elif o_staged and not o_staged_ok:
        raise RuntimeError(
            "o_staged needs conventional_bn64 with gqa_pack_m and group % 4 == 0"
        )
    # NT pays only on the staged epilogue's 1 KB stores; on the direct 32-byte-per-row stores it was 7-11% slower.
    if o_store_nt is None:
        o_store_nt = o_staged
    if o_store_nt and body_variant != "conventional_bn64":
        raise RuntimeError("o_store_nt applies to conventional_bn64 only")
    if head_dim_v is None:
        head_dim_v = head_dim
    if gqa_pack_m:
        if (
            body_variant != "conventional_bn64"
            or not paged
            or head_dim not in (128, 256)
            or head_dim_v != head_dim
            or (head_dim == 256 and kv_cache_layout != "linear")
        ):
            raise RuntimeError(
                "gqa_pack_m requires paged conventional_bn64 at D128, or D256 on the linear cache"
            )
        group = num_heads // num_kv_heads
        # 3 and 6 do not divide the 128-row tile: they take floor(128 / group) tokens and mask the tail rows.
        if group not in (1, 3, 4, 6, 8, 16):
            raise RuntimeError("gqa_pack_m supports GQA groups 1, 3, 4, 6, 8, and 16")
    if head_dim % 64:
        raise RuntimeError(
            f"fp8 flash attention needs head_dim % 64 == 0, got head_dim={head_dim}"
        )
    # D_CHUNKS == head_dim_v // 32 must land in [2, 6]: below 2 `_anchor_v_o`
    # aborts LLVM, above 6 the high D_CHUNKs come back wrong. Packed BN64 D256 is the exception.
    if head_dim_v % 32 or not (
        64 <= head_dim_v <= 192 or (gqa_pack_m and head_dim_v == 256)
    ):
        raise RuntimeError(
            "fp8 flash attention needs 64 <= head_dim_v <= 192 and head_dim_v % 32 == 0, "
            f"got head_dim_v={head_dim_v} (head_dim={head_dim})"
        )
    if kv_cache_layout not in ("linear", "shuffled"):
        raise RuntimeError(
            f"kv_cache_layout must be 'linear' or 'shuffled', got {kv_cache_layout!r}"
        )
    if out_dtype not in ("bf16", "f16"):
        raise RuntimeError(f"out_dtype must be 'bf16' or 'f16', got {out_dtype!r}")
    if kv_cache_layout == "shuffled" and not paged:
        raise RuntimeError("kv_cache_layout='shuffled' requires paged=True")
    if paged:
        if not varlen:
            raise RuntimeError("paged fp8 flash attention requires varlen=True")
        if (head_dim, head_dim_v) != (128, 128) and not (
            gqa_pack_m and head_dim == head_dim_v == 256
        ):
            raise RuntimeError(
                "paged fp8 flash attention requires head_dim == head_dim_v == 128, "
                f"got head_dim={head_dim}, head_dim_v={head_dim_v}"
            )
        if return_lse:
            raise RuntimeError("paged fp8 flash attention does not support return_lse")
    paged_bt_lds_size = 2048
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
    if kv_page_size is None:
        kv_page_size = block_n
    kv_page_size = int(kv_page_size)
    if kv_page_size != block_n and (
        kv_page_size not in (16, 32)
        or body_variant != "conventional_bn64"
        or not paged
        or kv_cache_layout != "linear"
    ):
        raise RuntimeError(
            f"kv_page_size must be {block_n}, or 16/32 with paged linear conventional_bn64; "
            f"got {kv_page_size}"
        )
    dense_kv_strides = (
        kv_page_size * default_stride_kv_n,
        default_stride_kv_n,
        head_dim,
    )
    if kv_strides is None:
        kv_strides = dense_kv_strides
    else:
        kv_strides = tuple(int(s) for s in kv_strides)
        if not paged or kv_cache_layout != "linear":
            raise RuntimeError(
                "kv_strides requires paged=True and kv_cache_layout='linear'"
            )
        if len(kv_strides) != 3:
            raise RuntimeError(
                f"kv_strides must be (page, token, head), got {kv_strides}"
            )
        page_stride, token_stride, head_stride = kv_strides
        # Loads are 16-byte vectors and the partial-tile bound covers one page from the
        # head's base, so every head's page_size x head_dim tile must sit inside its page.
        if (
            any(s <= 0 or s % 16 for s in kv_strides)
            or token_stride < head_dim
            or (num_kv_heads - 1) * head_stride
            + (kv_page_size - 1) * token_stride
            + head_dim
            > page_stride
            or page_stride >= 2**31
        ):
            raise RuntimeError(
                "kv_strides must be positive multiples of 16 with each head's page tile "
                f"inside its page, got {kv_strides} for {num_kv_heads} kv heads"
            )

    # Q/K/V use one-byte fp8 elements; bf16/f16 output uses two-byte elements.
    elem_bytes = 1
    out_elem_bytes = 2
    vec_kv = 16 // elem_bytes
    smem_k_pad = 16 // elem_bytes

    # Eight padded stripes avoid the BN64 wide K reader's two-way bank conflicts.
    # BN64 keeps one band over the whole head dim: one stripe per 16-byte head-dim chunk (k_stripe_layout).
    k_stripes = head_dim // 16 if body_variant == "conventional_bn64" else num_waves
    k_band_width = head_dim if body_variant == "conventional_bn64" else 128
    rows_per_wave_dma = -(-block_n // k_stripes)
    k_band_chunk, k_band_base, k_band_line_stride, k_band_global_d = [], [], [], []
    _off, _cursor = 0, 0
    while _off < head_dim:
        chunk = min(k_band_width, head_dim - _off)
        line_stride = rows_per_wave_dma * chunk + smem_k_pad
        k_band_chunk.append(chunk)
        k_band_base.append(_cursor)
        k_band_line_stride.append(line_stride)
        k_band_global_d.append(_off)
        _cursor += k_stripes * line_stride
        _off += chunk
    smem_k_tile_elems = _cursor
    k_ws_band, k_ws_off = [], []
    for _bi, chunk in enumerate(k_band_chunk):
        for _o in range(0, chunk, 64):
            k_ws_band.append(_bi)
            k_ws_off.append(_o)
    num_prefetch_k = 2 if body_variant == "conventional_bn64" else 6
    dualwave_swp_kv_per_buffer = smem_k_tile_elems
    lds_kv_total_size = num_prefetch_k * dualwave_swp_kv_per_buffer
    dualwave_swp_k_buf_base = tuple(
        i * dualwave_swp_kv_per_buffer for i in range(num_prefetch_k)
    )

    # The +128 covers the alignment the DMA base is rounded up to.
    eb_bf = 2
    fp8_v_tile_bytes = (block_n // 8) * (head_dim_v // 16) * 128
    vt_bf16_total = num_prefetch_k * (fp8_v_tile_bytes // eb_bf) + 128

    splitk = num_kv_splits > 1

    # BN64 loads Q straight into VGPRs: dropping the Q stage lets 3 WGs share a CU.
    qlds = head_dim <= 128 and body_variant != "conventional_bn64"

    # bn64's SharedStorage overlays one half of the staged O tile on kv and the other on vt, each in its own union.
    bn64 = body_variant == "conventional_bn64"
    o_stage_bytes = num_waves * rows_per_wave * head_dim_v * 2 if bn64 else 0
    # Every member is 16-byte aligned, so each struct field starts on a 16-byte boundary.
    lds_bytes = _round_up_16(
        max(lds_kv_total_size * elem_bytes, o_stage_bytes // 2)
    ) + _round_up_16(max(vt_bf16_total * eb_bf, o_stage_bytes // 2))
    if qlds:
        lds_bytes += block_m * head_dim * elem_bytes
    # bn64 reads page ids with scalar loads; only the default body stages the table in LDS.
    paged_bt_lds = paged and body_variant != "conventional_bn64"
    if paged_bt_lds:
        lds_bytes += paged_bt_lds_size * 4
    if lds_bytes > LDS_BYTES_GFX950:
        raise RuntimeError(
            f"fp8 flash attention head_dim={head_dim}/head_dim_v={head_dim_v} at block_m={block_m} "
            f"needs {lds_bytes} B of LDS, over the {LDS_BYTES_GFX950} B gfx950 workgroup limit. "
            "Largest head_dim_v that fits: 192 at head_dim 64/128/192, 160 at 256, 96 at 320; "
            "head_dim 384 and above never fits."
        )

    return DualwaveSwpFp8Traits(
        GQA_PACK_M=bool(gqa_pack_m),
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
        K_STRIPES=k_stripes,
        K_BAND_GLOBAL_D=tuple(k_band_global_d),
        K_WS_BAND=tuple(k_ws_band),
        K_WS_OFF=tuple(k_ws_off),
        DMA_BYTES=16,
        ELEM_BYTES=elem_bytes,
        OUT_ELEM_BYTES=out_elem_bytes,
        VEC_KV=vec_kv,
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
        PAGED=bool(paged),
        K_SHUFFLED=kv_cache_layout == "shuffled",
        V_SHUFFLED=kv_cache_layout == "shuffled",
        OUT_F16=out_dtype == "f16",
        PAGED_BT_LDS_SIZE=paged_bt_lds_size,
        BODY_VARIANT=body_variant,
        BATCH_CHUNKS=int(batch_chunks),
        # Rank-major order is a causal longest-first heuristic; non-causal blocks cost the same.
        INTERLEAVED=bool(interleaved) and bool(causal),
        XCD_GROUP=int(xcd_remap),
        # split_tile: (F, TMIN, TMAX, bias) of the host policy; only a causal split-KV kernel uses it.
        SPLIT_TILE=bool(split_tile) and bool(causal) and num_kv_splits > 1,
        SPLIT_TILE_F=float(split_tile[0]) if split_tile else 0.0,
        SPLIT_TILE_TMIN=int(split_tile[1]) if split_tile else 0,
        SPLIT_TILE_TMAX=int(split_tile[2]) if split_tile else 0,
        SPLIT_TILE_BIAS=float(split_tile[3]) if split_tile else 0.0,
        O_STAGED=bool(o_staged),
        O_STORE_NT=bool(o_store_nt),
        O_STAGE_BYTES=o_stage_bytes,
        KV_STRIDED=kv_strides != dense_kv_strides,
        KV_PAGE_STRIDE=kv_strides[0],
        KV_TOKEN_STRIDE=kv_strides[1],
        KV_HEAD_STRIDE=kv_strides[2],
        KV_PAGE_SIZE=kv_page_size,
        KV_SUBPAGES=block_n // kv_page_size,
    )


def dualwave_fp8_dma_per_iter(traits):
    rows_per_wave = -(-traits.BLOCK_N // traits.NUM_WAVES)
    k_instr = sum(
        -(-(rows_per_wave * (chunk // traits.VEC_KV)) // traits.WARP_SIZE)
        for chunk in traits.K_BAND_CHUNK
    )
    num_dma_v = (traits.BLOCK_N * (traits.HEAD_DIM_V // 16) * 16) // (
        traits.WARP_SIZE * traits.VEC_KV * traits.ELEM_BYTES
    )
    v_instr_min = num_dma_v // traits.NUM_WAVES
    return 2 * k_instr + 2 * v_instr_min


# Outer extent of a mode that never wraps: idx2crd lowers every mode as mod(div(i, stride), shape).
_UNBOUNDED = 2**31 - 1


def _bn64_compact_grid(traits):
    """conventional_bn64 launches a 1D grid of (slot, KV head) and finds each slot's sequence on device."""
    return traits.BODY_VARIANT == "conventional_bn64"


_NUM_XCDS = 8
XCD_REMAP_GROUPS = (0, 1, 2, 4, 8, 16)


def xcd_remap_linear(lin, n, group, select):
    """Bijection on [0, n): the hardware dispatches linear id lin to XCD lin % 8; return the logical id that
    workgroup should run so each XCD visit covers ``group`` consecutive logical ids.

    Ids split into windows of W = 8 * group. In a full window, XCD k gets the logical ids
    [base + k * group, base + (k + 1) * group), so the global (longest-first) order is kept at granularity W
    instead of becoming per-XCD as with one contiguous chunk per XCD. The tail window of rem = n % W ids
    uses the same form with per = rem // 8 and the first rem % 8 XCDs owning one extra id
    (start(k) = k * per + min(k, rem % 8)); a full window is that form with per = group, rem % 8 = 0.
    In both, the ids lin with lin % 8 = k in the window number per + (k < rem % 8) and land on
    consecutive logical ids starting at start(k), which tile the window, hence a bijection
    (op_tests/flydsl_tests/test_ua_xcd_remap.py enumerates it).

    ``select(cond, a, b)`` abstracts the conditional so the device trace and the host test share this.
    """
    window = _NUM_XCDS * group
    full_end = n // window * window
    rem = n - full_end
    in_tail = lin >= full_end
    per = select(in_tail, rem // _NUM_XCDS, group)
    extra = select(in_tail, rem % _NUM_XCDS, 0)
    xcd = lin % _NUM_XCDS
    local = lin % window // _NUM_XCDS
    return lin // window * window + xcd * per + select(xcd < extra, xcd, extra) + local


def _dsl_select(cond, a, b):
    return cond.select(a, b)


def bn64_logical_block(traits):
    """Compact-grid (bx, by) after the optional XCD remap; by is the KV split. Pure SGPR math on block ids, so
    the kernel entry can decide a dead split before any other setup."""
    bx = fx.Int32(fx.block_idx.x)
    by = fx.Int32(fx.block_idx.y)
    if const_expr(traits.XCD_GROUP > 0):
        # Workgroups sharing one (sequence, KV head) K/V are adjacent slots, Hkv logical ids apart, so the
        # group is XCD_GROUP slots x all Hkv heads: XCD_GROUP slots of every head land on one XCD's L2.
        # Dispatch linearises x fastest, then y (the KV split), so the XCD is (bx + by * gx) % 8; the
        # remap runs on that linear id over all planes and decodes back, keeping the hardware-XCD premise
        # true when gx is not a multiple of 8. A split thus may change plane, which only the split index
        # (not the K/V range sharing) depends on.
        gx = fx.Int32(gpu.grid_dim.x)
        lin = bx + by * gx
        lin = xcd_remap_linear(
            lin,
            gx * fx.Int32(gpu.grid_dim.y),
            traits.XCD_GROUP * traits.NUM_HEADS_KV,
            _dsl_select,
        )
        bx = lin % gx
        by = lin // gx
    return bx, by


def _tile_cost128(q, kv, nb, bq, valid):
    """128 x unified_attention_kernels._split_tile_cost_total's per-sequence term, in i64:
    nb * (2 c + 64) + bq * nb * (nb - 1) + 2 * (q - bq * (nb - 1)), c = kv - q, nb = ceil(q / bq).
    """
    q, kv, nb = fx.Int64(q), fx.Int64(kv), fx.Int64(nb)
    nbm1 = nb - fx.Int64(1)
    v = (
        nb * (fx.Int64(2) * (kv - q) + fx.Int64(64))
        + fx.Int64(bq) * nb * nbm1
        + fx.Int64(2) * (q - fx.Int64(bq) * nbm1)
    )
    return valid.select(v, fx.Int64(0))


def _wave_sum_i64(v, warp):
    """Butterfly sum of an i64 over the wave; each step shuffles both 32-bit halves (exact)."""
    for k in range_constexpr(warp.bit_length() - 1):
        lo = fx.Int32(v & fx.Int64(0xFFFFFFFF))
        hi = fx.Int32(v >> fx.Int64(32))
        o_lo = fx.Int64(fx.Int32(fx.shuffle_xor(lo, 1 << k, warp))) & fx.Int64(
            0xFFFFFFFF
        )
        o_hi = fx.Int64(fx.Int32(fx.shuffle_xor(hi, 1 << k, warp)))
        v = v + ((o_hi << fx.Int64(32)) | o_lo)
    return v


def _split_tile_s_dev(traits, c, tot, s_cap):
    """Device mirror of unified_attention_kernels._split_tile_s: count the thresholds k = 1..4 that
    max(min(F c / tot, c / TMIN), c / TMAX) reaches, s = min(2**e, s_cap). Each threshold constant is the host's
    own f64 product, the c-only tests are exact integer compares, and F c >= t tot is one f64 compare, so the
    result equals the host's bit for bit."""
    c_i = fx.Int32(c)
    c_f = fx.Float64(fx.Int64(c))
    e = fx.Int32(0)
    bias = 2.0**traits.SPLIT_TILE_BIAS
    for k in range_constexpr(1, 5):
        t = (2.0**k) / bias
        # Integer c: c >= x <=> c >= ceil(x).
        ge_max = c_i >= fx.Int32(math.ceil(t * traits.SPLIT_TILE_TMAX))
        ge_min = c_i >= fx.Int32(math.ceil(t * traits.SPLIT_TILE_TMIN))
        ge_f = fx.Float64(traits.SPLIT_TILE_F) * c_f >= fx.Float64(t) * tot
        ge = (ge_f | ge_max) & (ge_min | ge_max)
        e = e + ge.select(fx.Int32(1), fx.Int32(0))
    s = fx.Int32(1) << e
    return (s < s_cap).select(s, s_cap)


def _init_dualwave_thread_mapping(ctx):
    """Set block/wave/lane/head indices on a dualwave-style context.

    Sets h_idx / q_block_idx / batch_idx / split_idx and the lane decomposition."""
    traits = ctx.traits
    batch_interleave_group = traits.BATCH_INTERLEAVE_GROUP
    compact = _bn64_compact_grid(traits)
    if const_expr(compact):
        # Grid x = Hkv * slot + KV head; init_sequence_lengths maps the slot to (sequence, q-block).
        bx, ctx.xcd_by = bn64_logical_block(traits)
        head_slot = fx.idx2crd(
            bx,
            fx.make_layout((traits.NUM_HEADS_KV, _UNBOUNDED), (1, traits.NUM_HEADS_KV)),
        )
        ctx.h_idx = fx.Int64(fx.Int32(head_slot[0].unpack()))
        ctx.slot_i32 = fx.Int32(head_slot[1].unpack())
    elif const_expr(batch_interleave_group > 1):
        linear_head_batch = fx.Int64(fx.block_idx.x)
        ctx.h_idx = linear_head_batch % traits.NUM_HEADS_Q
        ctx.batch_idx = (
            fx.Int64(fx.block_idx.z) * batch_interleave_group
            + linear_head_batch // traits.NUM_HEADS_Q
        )
        if const_expr(traits.GQA_PACK_M):
            ctx.h_idx = linear_head_batch % traits.NUM_HEADS_KV
            ctx.batch_idx = (
                fx.Int64(fx.block_idx.z) * batch_interleave_group
                + linear_head_batch // traits.NUM_HEADS_KV
            )
        ctx.q_block_idx = fx.Int64(fx.block_idx.y)
    else:
        ctx.h_idx = fx.Int64(fx.block_idx.x)
        ctx.q_block_idx = fx.Int64(fx.block_idx.y)
    if const_expr(traits.SPLITK and compact):
        # The compact grid's (remapped) y axis is the KV split.
        ctx.split_idx = ctx.xcd_by
    elif const_expr(traits.SPLITK):
        ctx.bz_idx = fx.Int64(fx.block_idx.z)
        ctx.batch_idx = ctx.bz_idx // traits.NUM_KV_SPLITS
        ctx.split_idx = ctx.bz_idx % traits.NUM_KV_SPLITS
    elif const_expr(batch_interleave_group > 1 or compact):
        ctx.split_idx = None
    else:
        ctx.batch_idx = fx.Int64(fx.block_idx.z)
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
    # Packed GQA tiles BLOCK_M packed rows, i.e. BLOCK_M // group query tokens.
    block_q = traits.BLOCK_M
    if const_expr(traits.GQA_PACK_M):
        block_q = traits.BLOCK_M // traits.GQA_GROUP_SIZE
    if const_expr(not compact):
        ctx.q_start = ctx.q_block_idx * block_q

    ctx.h_kv_idx = ctx.h_idx % traits.NUM_HEADS_KV
    ctx.group_id = ctx.h_idx // traits.NUM_HEADS_KV
    ctx.q_head_idx = ctx.h_kv_idx * traits.GQA_GROUP_SIZE + ctx.group_id
    ctx.kv_head_idx = ctx.h_kv_idx
    if const_expr(traits.GQA_PACK_M):
        ctx.q_head_idx = ctx.h_kv_idx * traits.GQA_GROUP_SIZE


def _init_dualwave_q_row(ctx):
    """Set q_row / q_row_i32 / q_start_pos_i32 on a dualwave-style context."""
    traits = ctx.traits
    ctx.q_row_in_block = ctx.wave_q_offset + ctx.lane_mod_32
    ctx.q_start_pos_i32 = fx.Int32(ctx.q_start + ctx.wave_id_uni * traits.ROWS_PER_WAVE)
    ctx.q_row = ctx.q_start + ctx.q_row_in_block
    if const_expr(traits.GQA_PACK_M):
        packed_rows = fx.make_layout(
            (traits.BLOCK_M // traits.GQA_GROUP_SIZE, traits.GQA_GROUP_SIZE),
            (traits.GQA_GROUP_SIZE, 1),
        )
        G = traits.GQA_GROUP_SIZE
        if const_expr(traits.BLOCK_M % G == 0):
            coord = fx.idx2crd(fx.Int64(ctx.q_row_in_block), packed_rows)
            ctx.q_row = ctx.q_start + fx.Int64(coord[0].unpack())
            ctx.q_head_row = ctx.q_head_idx + fx.Int64(coord[1].unpack())
            ctx.q_start_pos_i32 = fx.Int32(
                ctx.q_start + ctx.wave_id_uni * traits.ROWS_PER_WAVE // G
            )
        else:
            # Flattened rows r -> (token r // G, head r % G) over floor(BLOCK_M / G) tokens. The tail rows
            # (BLOCK_M % G) alias the last valid row: they compute and store the same bytes, so they need no
            # predicate and never touch the next q-block's tokens. Unbounded outer mode: no wrap to fold away.
            last = (traits.BLOCK_M // G) * G - 1
            r = fx.Int32(ctx.q_row_in_block)
            r = (r < fx.Int32(last)).select(r, fx.Int32(last))
            flat_rows = fx.make_layout((_UNBOUNDED, G), (G, 1))
            coord = fx.idx2crd(r, flat_rows)
            ctx.q_row = ctx.q_start + fx.Int64(fx.Int32(coord[0].unpack()))
            ctx.q_head_row = ctx.q_head_idx + fx.Int64(fx.Int32(coord[1].unpack()))
            # Wave-uniform first and last token of the wave's rows, for the causal skip tests.
            w_row0 = fx.Int32(ctx.wave_id_uni) * fx.Int32(traits.ROWS_PER_WAVE)
            w_last = w_row0 + fx.Int32(traits.ROWS_PER_WAVE - 1)
            w_last = (w_last < fx.Int32(last)).select(w_last, fx.Int32(last))
            q_start_i32 = fx.Int32(ctx.q_start)
            ctx.q_start_pos_i32 = q_start_i32 + w_row0 // fx.Int32(G)
            ctx.q_last_pos_i32 = q_start_i32 + w_last // fx.Int32(G)
    ctx.q_row_i32 = fx.Int32(ctx.q_row)


class DualwaveFp8KernelContext:
    """Shared per-kernel state for the gfx950 dualwave fp8 attention helpers.

    Byte-addressed Q/K/V, Q/K descales for logits, a V descale for output, and LDS
    staging."""

    def __init__(
        self,
        traits_or_ctx,
        Q=None,
        K=None,
        V=None,
        O=None,
        Workspace=None,
        CuSeqQ=None,
        CuSeqKv=None,
        QDescale=None,
        KDescale=None,
        VDescale=None,
        LSE=None,
        seq_len=None,
        seq_len_kv=None,
        stride_q_n=None,
        stride_kv_n=None,
        softmax_scale=None,
        lse_stride_h=None,
        BlockTable=None,
        block_table_stride=None,
        batch_size=None,
        kv_splits_rt=None,
    ):
        if isinstance(traits_or_ctx, DualwaveFp8KernelContext):
            self.__dict__.update(traits_or_ctx.__dict__)
            self.ctx_ref = getattr(traits_or_ctx, "ctx_ref", traits_or_ctx)
            return
        self.ctx_ref = self
        self.traits = traits_or_ctx
        self.Q = Q
        self.K = K
        self.V = V
        self.O = O
        self.Workspace = Workspace
        self.CuSeqQ = CuSeqQ
        self.CuSeqKv = CuSeqKv
        self.QDescale = QDescale
        self.KDescale = KDescale
        self.VDescale = VDescale
        self.LSE = LSE
        self.seq_len = seq_len
        self.seq_len_kv = seq_len_kv
        self.stride_q_n = stride_q_n
        self.stride_kv_n = stride_kv_n
        self.softmax_scale = softmax_scale
        self.lse_stride_h = lse_stride_h
        self.BlockTable = BlockTable
        self.block_table_stride = block_table_stride
        self.batch_size = batch_size
        self.kv_splits_rt = kv_splits_rt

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
        self.seq_len_kv_v = fx.Index(self.seq_len_kv)
        if const_expr(traits.RETURN_LSE):
            self.lse_stride_h_v = fx.Index(self.lse_stride_h)
        self.stride_q_n_v = fx.Index(self.stride_q_n)
        if const_expr(traits.KV_STRIDED):
            self.stride_kv_n_v = fx.Index(traits.KV_TOKEN_STRIDE)
        else:
            self.stride_kv_n_v = fx.Index(self.stride_kv_n)
        if traits.HEAD_DIM_V == traits.HEAD_DIM:
            self.stride_v_n_v = self.stride_kv_n_v
            self.stride_o_n_v = self.stride_q_n_v
        else:
            self.stride_v_n_v = traits.DEFAULT_STRIDE_V_N
            self.stride_o_n_v = traits.DEFAULT_STRIDE_O_N

    def init_causal_lpt_order(self):
        """Issue causal q-blocks longest-first by reversing the q-block grid axis.

        Causal work per q-block grows with the block index and workgroups dispatch in
        flattened-id order, so the natural order issues the heaviest block last and the
        makespan carries its tail. Must run after init_thread_mapping and before
        init_sequence_lengths / init_tile_bounds / init_q_row read q_start.
        """
        traits = self.traits
        block_q = traits.BLOCK_M
        if const_expr(traits.GQA_PACK_M):
            block_q = traits.BLOCK_M // traits.GQA_GROUP_SIZE
        num_q_blocks = (self.seq_len_v + block_q - 1) // block_q
        self.q_block_idx = num_q_blocks - 1 - fx.Int64(fx.block_idx.y)
        self.q_start = self.q_block_idx * block_q

    def init_lds(self, shared_storage):
        st = fx.SharedAllocator().allocate(shared_storage)
        # A struct holding a union cannot be peeked whole (FlyDSL 0.5.0), so resolve each leaf.
        if const_expr(hasattr(st, "ko")):
            lds = _LdsViews(
                kv=st.ko.kv.peek(),
                vt=st.vo.vt.peek(),
                q=st.q.peek(),
                o_lo=st.ko.o.peek(),
                o_hi=st.vo.o.peek(),
            )
        else:
            whole = st.peek()
            lds = _LdsViews(
                kv=whole.kv, vt=whole.vt, q=whole.q, bt=getattr(whole, "bt", None)
            )
        self.lds = lds
        self.lds_kv_base_idx = fx.Index(fx.ptrtoint(lds.kv.ptr))
        self.lds_vt_base_idx = fx.Index(fx.ptrtoint(lds.vt.ptr))
        self.lds_q_base_idx = fx.Index(fx.ptrtoint(lds.q.ptr))

    def init_thread_mapping(self):
        _init_dualwave_thread_mapping(self)

    def init_dma_thread_offsets(self):
        traits = self.traits
        self.lane_in_warp = self.tid % traits.WARP_SIZE

    def _init_compact_sequence(self, cuq_div, cuk_div, cu_atom, cu_v1i32):
        """Map this workgroup's slot to (sequence, q-block) with a wave-wide scan of cu_seqlens_q.

        Sequence b owns slots [start[b], start[b + 1]) with start[b] = sum_{i<b} ceil(len_i / BLOCK_Q): real
        blocks pack contiguously and the grid's total_q // BLOCK_Q + B slots leave all spares at the tail, so
        spares do not shift real workgroups across XCDs/CUs. Lane l of chunk c holds cu_q[64 c + l] and
        seqused_k[64 c + l]; BATCH_CHUNKS >= ceil((B + 1) / 64) so cu_q[B], the last sequence's end, has a lane
        too. Lane l scans ceil(len_{l-1} / BLOCK_Q) to start[l]; slots past start[B] map past the last end (no rows).
        """
        traits = self.traits
        block_q = traits.BLOCK_M // traits.GQA_GROUP_SIZE

        def _q_blocks(n):
            # ceil(n / block_q): a shift for power-of-two block_q, else a constant divide (magic multiply).
            if const_expr(block_q & (block_q - 1) == 0):
                return fx.Int32(
                    fx.arith.shrui(
                        n + fx.Int32(block_q - 1), fx.Int32(block_q.bit_length() - 1)
                    )
                )
            return (n + fx.Int32(block_q - 1)) // fx.Int32(block_q)

        warp = traits.WARP_SIZE
        nb = fx.Int32(self.batch_size)
        slot = self.slot_i32
        lane = fx.Int32(self.lane)
        count = fx.Int32(0)
        n_bad = fx.Int32(0)
        carry = fx.Int32(0)
        cu_lanes, kv_lanes, start_lanes = [], [], []
        # SPLIT_TILE: this lane's share of 128 * tot / Hkv (the closed-form tile cost, exact in i64).
        cost128 = fx.Int64(0)
        # Entry i of the scan lives in lane i % warp of chunk i // warp.
        lane_chunk = fx.make_layout((warp, _UNBOUNDED), (1, warp))
        for c in range_constexpr(traits.BATCH_CHUNKS):
            l_i32 = fx.Int32(fx.get_scalar(fx.crd2idx((lane, c), lane_chunk)))
            # Lanes past the batch re-read the last entry rather than run off the tensor.
            lq = (l_i32 < nb).select(l_i32, nb)
            lk = (l_i32 < nb).select(l_i32, nb - fx.Int32(1))
            cu_l = fx.Int32(
                Vec(_load_elem(cuq_div, lq, cu_atom, cu_v1i32), (1,), fx.Int32)[0]
            )
            kv_l = fx.Int32(
                Vec(_load_elem(cuk_div, lk, cu_atom, cu_v1i32), (1,), fx.Int32)[0]
            )
            cu_lanes.append(cu_l)
            kv_lanes.append(kv_l)
            if const_expr(c == 0):
                # Slots count from cu_q[0], which need not be 0. Raw rocdl op: no stable uniform-broadcast API.
                self.cu_q0 = fx.Int32(rocdl.readfirstlane(T.i32, as_mlir_value(cu_l)))
                # Uniform-KV reference for the INTERLEAVED check below; same broadcast as cu_q0.
                kv0 = fx.Int32(rocdl.readfirstlane(T.i32, as_mlir_value(kv_l)))
            rel = cu_l - self.cu_q0
            # Lane l takes cu_q[l - 1]; lane 0 takes the previous chunk's last entry (itself in chunk 0: len 0).
            if const_expr(c == 0):
                prev_last = cu_l
            else:
                # Raw rocdl op: no stable uniform-broadcast API.
                prev_last = fx.Int32(
                    rocdl.readlane(
                        T.i32,
                        as_mlir_value(cu_lanes[c - 1]),
                        as_mlir_value(fx.Int32(warp - 1)),
                    )
                )
            cu_prev = (lane == fx.Int32(0)).select(
                prev_last, fx.shuffle_up(cu_l, 1, warp)
            )
            start_l = _q_blocks(cu_l - cu_prev)
            if const_expr(traits.SPLIT_TILE):
                # Lane g = 64 c + l holds sequence g - 1's q length; its KV length comes from lane g - 1.
                if const_expr(c == 0):
                    kv_prev_last = kv_l
                else:
                    # Raw rocdl op: no stable uniform-broadcast API.
                    kv_prev_last = fx.Int32(
                        rocdl.readlane(
                            T.i32,
                            as_mlir_value(kv_lanes[c - 1]),
                            as_mlir_value(fx.Int32(warp - 1)),
                        )
                    )
                kv_prev = (lane == fx.Int32(0)).select(
                    kv_prev_last, fx.shuffle_up(kv_l, 1, warp)
                )
                cost128 = cost128 + _tile_cost128(
                    cu_l - cu_prev,
                    kv_prev,
                    start_l,
                    block_q,
                    (l_i32 >= fx.Int32(1)) & (l_i32 <= nb),
                )
            # Inclusive log-step scan of the previous sequences' block counts.
            for k in range_constexpr(warp.bit_length() - 1):
                off = 1 << k
                up = fx.shuffle_up(start_l, off, warp)
                start_l = start_l + (lane >= fx.Int32(off)).select(up, fx.Int32(0))
            start_l = start_l + carry
            if const_expr(c + 1 < traits.BATCH_CHUNKS):
                # Raw rocdl op: no stable uniform-broadcast API. Carries the running start into the next chunk.
                carry = fx.Int32(
                    rocdl.readlane(
                        T.i32, as_mlir_value(start_l), as_mlir_value(fx.Int32(warp - 1))
                    )
                )
            start_lanes.append(start_l)
            hit = (l_i32 < nb) & (start_l <= slot)
            # Raw rocdl op: no stable wave-vote API. The popcount of starts at or below the slot is b + 1.
            count = count + fx.Int32(
                fx.math.ctpop(fx.Int64(rocdl.ballot(T.i64, as_mlir_value(hit))))
            )
            if const_expr(traits.INTERLEAVED):
                # Lane nb re-reads the last seqused_k (lk clamp), so the KV compare is safe for it too.
                bad = (l_i32 <= nb) & (
                    (rel != l_i32 * fx.Int32(self.seq_len)) | (kv_l != kv0)
                )
                # Raw rocdl op: no stable wave-vote API.
                n_bad = n_bad + fx.Int32(
                    fx.math.ctpop(fx.Int64(rocdl.ballot(T.i64, as_mlir_value(bad))))
                )
        if const_expr(traits.SPLIT_TILE):
            # Wave sum, then tot = Hkv * sum / 128 exactly in f64 (the sum stays far below 2**53). The sum is
            # wave-uniform; readfirstlane (raw rocdl op, no stable uniform-broadcast API) keeps it in SGPRs
            # through the prologue instead of two VGPRs.
            tot128 = _wave_sum_i64(cost128, warp)
            lo = fx.Int32(rocdl.readfirstlane(T.i32, as_mlir_value(fx.Int32(tot128))))
            hi = fx.Int32(
                rocdl.readfirstlane(
                    T.i32, as_mlir_value(fx.Int32(tot128 >> fx.Int64(32)))
                )
            )
            tot128 = (fx.Int64(hi) << fx.Int64(32)) | (
                fx.Int64(lo) & fx.Int64(0xFFFFFFFF)
            )
            self.split_tot = fx.Float64(
                tot128 * fx.Int64(traits.NUM_HEADS_KV)
            ) * fx.Float64(1.0 / 128)
        # Raw rocdl op: count is wave-uniform, but LLVM cannot prove it after the ctpop sum.
        b_i32 = fx.Int32(rocdl.readfirstlane(T.i32, as_mlir_value(count - fx.Int32(1))))
        if const_expr(traits.INTERLEAVED):
            # Rank-major (slot = rank * B + b) is global longest-first for a uniform batch (uniform q and KV
            # lengths; with ragged KV the longest sequences would land in the last rank groups). It is only a
            # hint: a ragged batch (e.g. a CUDA-graph replay) keeps the compact map, which the same grid covers.
            uniform = n_bad == fx.Int32(0)
            b_i32 = uniform.select(slot % nb, b_i32)

        def _lane_value(vals, idx):
            # Raw rocdl op: readlane fetches the owner lane's entry with no second memory round trip.
            crd = fx.idx2crd(idx, lane_chunk)
            lane_idx = fx.Int32(crd[0].unpack())
            chunk = fx.Int32(crd[1].unpack())
            out = fx.Int32(
                rocdl.readlane(T.i32, as_mlir_value(vals[0]), as_mlir_value(lane_idx))
            )
            for c in range_constexpr(1, len(vals)):
                v = fx.Int32(
                    rocdl.readlane(
                        T.i32, as_mlir_value(vals[c]), as_mlir_value(lane_idx)
                    )
                )
                out = (chunk == fx.Int32(c)).select(v, out)
            return out

        q_base_i32 = _lane_value(cu_lanes, b_i32)
        self.batch_idx = fx.Int64(b_i32)
        self.q_tok_base = fx.Index(q_base_i32)
        self.q_tok_end = fx.Index(_lane_value(cu_lanes, b_i32 + fx.Int32(1)))
        self.kv_tok_base = fx.Index(0)
        self.kv_tok_end = fx.Index(_lane_value(kv_lanes, b_i32))
        self.seqlen_q_v = self.q_tok_end - self.q_tok_base
        self.seqlen_kv_v = self.kv_tok_end
        self.seqlen_kv_i32 = fx.Int32(self.seqlen_kv_v)

        rank = slot - _lane_value(start_lanes, b_i32)
        if const_expr(traits.INTERLEAVED):
            rank = uniform.select(slot // nb, rank)
        # A sequence's q-blocks run longest-first (causal work grows with the block index, and workgroups
        # dispatch in id order); ranks past its blocks stay past its end. i32: SALU has no 64-bit ordered compare.
        seqlen_q_i32 = fx.Int32(self.seqlen_q_v)
        num_q_blocks = _q_blocks(seqlen_q_i32)
        q_block = (rank < num_q_blocks).select(num_q_blocks - fx.Int32(1) - rank, rank)
        self.q_block_idx = fx.Int64(q_block)
        self.q_start = fx.Index(q_block * fx.Int32(block_q))

        # Page ids come from scalar loads, not an LDS-staged table. The descriptor is bounded by the table's
        # extent; reads stay inside the sequence's row anyway (page_id_smem clamps to [0, t_end - 1]).
        self.bt_buf = fx.get_iter(
            fx.rocdl.make_buffer_tensor(self.BlockTable, max_size=False)
        )
        self.bt_row_i32 = b_i32 * fx.Int32(self.block_table_stride)
        # Tile 0's page rides this lookup's round trip; init_tile_bounds zeroes it for an empty segment.
        self.page0_raw = fx.rocdl.s_buffer_load(self.bt_buf, self.bt_row_i32)

    def page_ids(self, tile, lower_clamp=True):
        """Pages of KV tile ``tile`` as a list: [page_id_smem] for full pages, else its KV_SUBPAGES table entries.

        At sub-pages the tile is clamped as in page_id_smem; entries past the sequence's last page may be read
        (padding, the next row, or 0 past the table), but nothing is loaded from them: K lanes past the end read
        the tile's first token and kv_page_div gives V views no records.
        """
        traits = self.traits
        if const_expr(traits.KV_SUBPAGES == 1):
            return [self.page_id_smem(tile, lower_clamp)]
        tile = fx.Int32(tile)
        last = fx.Int32(self.split_t_end) - fx.Int32(1)
        clamped = (tile < last).select(tile, last)
        if const_expr(lower_clamp):
            clamped = (clamped > fx.Int32(0)).select(clamped, fx.Int32(0))
        base = self.bt_row_i32 + clamped * fx.Int32(traits.KV_SUBPAGES)
        return [
            fx.rocdl.s_buffer_load(self.bt_buf, base + fx.Int32(i))
            for i in range(traits.KV_SUBPAGES)
        ]

    def page_id_smem(self, tile, lower_clamp=True):
        """Page of KV tile ``tile`` clamped into [0, t_end - 1]: one s_buffer_load into an SGPR.

        The clamp keeps the read inside the row's valid entries, so table padding is never read. Drop the lower
        clamp only where tile >= 0 is known.
        """
        tile = fx.Int32(tile)
        last = fx.Int32(self.split_t_end) - fx.Int32(1)
        clamped = (tile < last).select(tile, last)
        if const_expr(lower_clamp):
            clamped = (clamped > fx.Int32(0)).select(clamped, fx.Int32(0))
        return fx.rocdl.s_buffer_load(self.bt_buf, self.bt_row_i32 + clamped)

    def init_sequence_lengths(self):
        traits = self.traits
        if const_expr(_bn64_compact_grid(traits)):
            self._init_compact_sequence(
                fx.logical_divide(
                    fx.rocdl.make_buffer_tensor(self.CuSeqQ), fx.make_layout(1, 1)
                ),
                fx.logical_divide(
                    fx.rocdl.make_buffer_tensor(self.CuSeqKv), fx.make_layout(1, 1)
                ),
                fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32),
                Vec.make_type(1, fx.Int32),
            )
        elif const_expr(traits.VARLEN):
            _cuq_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(self.CuSeqQ), fx.make_layout(1, 1)
            )
            _cuk_div = fx.logical_divide(
                fx.rocdl.make_buffer_tensor(self.CuSeqKv), fx.make_layout(1, 1)
            )
            _cu_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
            _cu_v1i32 = Vec.make_type(1, fx.Int32)

            self.q_tok_base = _cu_load(_cuq_div, self.batch_idx, _cu_atom, _cu_v1i32)
            self.q_tok_end = _cu_load(_cuq_div, self.batch_idx + 1, _cu_atom, _cu_v1i32)
            if const_expr(traits.PAGED):
                self.kv_tok_base = fx.Index(0)
                self.kv_tok_end = _cu_load(
                    _cuk_div, self.batch_idx, _cu_atom, _cu_v1i32
                )
                self.seqlen_q_v = self.q_tok_end - self.q_tok_base
                self.seqlen_kv_v = self.kv_tok_end
            else:
                self.kv_tok_base = _cu_load(
                    _cuk_div, self.batch_idx, _cu_atom, _cu_v1i32
                )
                self.kv_tok_end = _cu_load(
                    _cuk_div, self.batch_idx + 1, _cu_atom, _cu_v1i32
                )
                self.seqlen_q_v = self.q_tok_end - self.q_tok_base
                self.seqlen_kv_v = self.kv_tok_end - self.kv_tok_base
            self.seqlen_kv_i32 = fx.Int32(self.seqlen_kv_v)
        else:
            self.q_tok_base = self.batch_idx * self.seq_len_v
            self.kv_tok_base = self.batch_idx * self.seq_len_kv_v
            self.q_tok_end = (self.batch_idx + 1) * self.seq_len_v
            self.kv_tok_end = (self.batch_idx + 1) * self.seq_len_kv_v
            self.seqlen_q_v = self.seq_len_v
            self.seqlen_kv_v = self.seq_len_kv_v
            self.seqlen_kv_i32 = self.seq_len_kv
        self.delta_i32 = fx.Int32(self.seqlen_kv_i32 - fx.Int32(self.seqlen_q_v))
        self.q_gmem_elem_offset = (
            self.q_tok_base + self.q_start
        ) * self.stride_q_n_v + self.q_head_idx * traits.HEAD_DIM
        if const_expr(traits.PAGED and traits.KV_STRIDED):
            self.kv_gmem_elem_offset = self.kv_head_idx * traits.KV_HEAD_STRIDE
            self.v_gmem_elem_offset = self.kv_head_idx * traits.KV_HEAD_STRIDE
        elif const_expr(traits.PAGED):
            self.kv_gmem_elem_offset = self.kv_head_idx * traits.HEAD_DIM
            if const_expr(traits.K_SHUFFLED):
                self.kv_gmem_elem_offset *= traits.BLOCK_N
            self.v_gmem_elem_offset = self.kv_head_idx * traits.HEAD_DIM_V
            if const_expr(traits.V_SHUFFLED):
                self.v_gmem_elem_offset *= traits.BLOCK_N
        else:
            self.kv_gmem_elem_offset = (
                self.kv_tok_base * self.stride_kv_n_v
                + self.kv_head_idx * traits.HEAD_DIM
            )
            self.v_gmem_elem_offset = (
                self.kv_tok_base * self.stride_v_n_v
                + self.kv_head_idx * traits.HEAD_DIM_V
            )

    def init_descriptors(self):
        traits = self.traits
        eb = traits.ELEM_BYTES
        q_nrec_bytes = as_mlir_value(self.q_tok_end * self.stride_q_n_v * eb)
        kv_nrec_bytes = as_mlir_value(self.kv_tok_end * self.stride_kv_n_v * eb)
        v_nrec_bytes = as_mlir_value(self.kv_tok_end * self.stride_v_n_v * eb)
        o_nrec_bytes = as_mlir_value(
            self.q_tok_end * self.stride_o_n_v * traits.OUT_ELEM_BYTES
        )

        def _make_buf_div(tensor, nrec_bytes):
            # fp8 Q/K/V buffer views are i8-typed so DMA and register loads share one
            # byte view.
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
        if const_expr(traits.PAGED):
            self.k_div = None
            self.v_div = None
            if const_expr(traits.KV_STRIDED):
                self.page_byte_stride = fx.Int64(traits.KV_PAGE_STRIDE)
            elif const_expr(traits.BODY_VARIANT == "conventional_bn64"):
                # The router (_strides_ok) passes stride_kv_n == num_kv_heads * head_dim for the dense layout, so the
                # page stride is a compile-time constant and page -> byte offset becomes a shift.
                self.page_byte_stride = fx.Int64(
                    traits.KV_PAGE_SIZE * traits.DEFAULT_STRIDE_KV_N
                )
            else:
                self.page_byte_stride = fx.Int64(traits.BLOCK_N) * fx.Int64(
                    self.stride_kv_n_v
                )
            self.page_layout = fx.make_layout(
                fx.Int32(self.page_byte_stride), fx.Int32(1)
            )
            self.k_iter = fx.get_iter(self.K)
            self.v_iter = fx.get_iter(self.V)
            if const_expr(traits.BODY_VARIANT != "conventional_bn64"):
                # bn64 reads page ids through bt_buf (_init_compact_sequence).
                self.block_table_stride_v = fx.Index(self.block_table_stride)
                self.bt_div = fx.logical_divide(
                    fx.rocdl.make_buffer_tensor(self.BlockTable), fx.make_layout(1, 1)
                )
                self.bt_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), fx.Int32)
        else:
            self.k_div = _make_buf_div(self.K, kv_nrec_bytes)
            self.v_div = _make_buf_div(self.V, v_nrec_bytes)
        self.o_div = fx.logical_divide(
            fx.rocdl.make_buffer_tensor(self.O, num_records_bytes=o_nrec_bytes),
            fx.make_layout(1, 1),
        )

    def kv_page_div(self, which, page_id, tile_start, real_tile=False):
        """View of one cache page whose records stop at the sequence end; ``tile_start`` is the page's first token.

        Below BLOCK_N, V takes one view per cache page, so its base stays 64-bit and the pool may exceed 2**31
        bytes.
        """
        base_iter = self.k_iter if which == "k" else self.v_iter
        # Bounds follow the logical tile, not the clamped page id: invalid-token
        # V must be zero even when the last page contains stale fp8 NaNs.
        # Signed: tiles wholly past the sequence end would underflow in index math.
        shuffled = (which == "k" and self.traits.K_SHUFFLED) or (
            which == "v" and self.traits.V_SHUFFLED
        )
        if const_expr(self.traits.BODY_VARIANT == "conventional_bn64" and not shuffled):
            # i32 tile math: SALU has no 64-bit ordered compare. No max/min clamp: it combines into VALU v_med3_i32
            # and the descriptor then needs a readfirstlane waterfall. Shuffled keeps i64: an i32 compare there
            # reschedules the causal body into a spill at 168 VGPR.
            remaining = self.seqlen_kv_i32 - fx.Int32(tile_start)
            if const_expr(self.traits.KV_STRIDED):
                # Page-relative: the head's tokens start at its head offset, not at zero.
                full = fx.Int32(self.traits.KV_PAGE_STRIDE)
                part = fx.Int32(self.kv_gmem_elem_offset) + remaining * fx.Int32(
                    self.traits.KV_TOKEN_STRIDE
                )
            else:
                full = fx.Int32(
                    self.traits.KV_PAGE_SIZE * self.traits.DEFAULT_STRIDE_KV_N
                )
                part = remaining * fx.Int32(self.traits.DEFAULT_STRIDE_KV_N)
            nrec = fx.Int64(
                (remaining > fx.Int32(0)).select(
                    (remaining < fx.Int32(self.traits.KV_PAGE_SIZE)).select(part, full),
                    fx.Int32(0),
                )
            )
        else:
            remaining = fx.Int64(self.seqlen_kv_v) - fx.Int64(tile_start)
            valid = (remaining > fx.Int64(0)).select(remaining, fx.Int64(0))
            valid = (valid < fx.Int64(self.traits.BLOCK_N)).select(
                valid, fx.Int64(self.traits.BLOCK_N)
            )
            if const_expr(self.traits.KV_STRIDED):
                nrec = fx.Int64(self.kv_gmem_elem_offset) + valid * fx.Int64(
                    self.traits.KV_TOKEN_STRIDE
                )
            else:
                nrec = valid * fx.Int64(self.stride_kv_n_v)
            if const_expr(shuffled and real_tile):
                # The caller proved tile_start < seqlen_kv; the K tail sentinel still masks a partial tile.
                nrec = self.page_byte_stride
            elif const_expr(shuffled):
                nrec = (valid > fx.Int64(0)).select(self.page_byte_stride, fx.Int64(0))
        return _make_page_view(
            base_iter,
            page_id,
            self.page_byte_stride,
            nrec,
            self.page_layout,
        )

    def init_atoms_and_lds_ptrs(self):
        traits = self.traits
        self.load_atom_128 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Int32)
        self.load_atom_64 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.Int32)
        self.store_atom_64 = fx.make_copy_atom(fx.rocdl.BufferCopy64b(), fx.Int32)
        if const_expr(traits.O_STORE_NT):
            self.store_atom_128 = fx.make_copy_atom(
                fx.rocdl.BufferCopy128b(2), fx.Int32
            )
        else:
            self.store_atom_128 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.Int32)
        self.dma_atom = fx.make_copy_atom(fx.rocdl.BufferCopyLDS128b(), 128)
        self.o_store_reg = fx.make_rmem_tensor(fx.make_layout(2, 1), fx.Int32)
        self.o_store_reg_128 = fx.make_rmem_tensor(fx.make_layout(4, 1), fx.Int32)
        # fp8 global->LDS DMA uses i8 destination typing; K/V LDS reads are byte-addressed.
        self.lds_ptr_ty = fx.PointerType.get(fx.Int8.ir_type, 2, traits.DMA_BYTES)

    def issue_descale_loads(self):
        """Issue the three descale loads; at kernel entry they share the sequence lookup's memory round trip."""

        self._descales = (
            _load_scalar_f32(self.QDescale),
            _load_scalar_f32(self.KDescale),
            _load_scalar_f32(self.VDescale),
        )

    def init_descale(self):
        c_log2e_f = fx.Float32(_LOG2E)
        c_sm_scale_log2e = self.softmax_scale * c_log2e_f
        if const_expr(getattr(self, "_descales", None) is not None):
            _qd, _kd, self.vd_fp8 = self._descales
        else:
            _qd = _load_scalar_f32(self.QDescale)
            _kd = _load_scalar_f32(self.KDescale)
            self.vd_fp8 = _load_scalar_f32(self.VDescale)
        # fp8 feeds raw Q/K into the MFMA, so q/k descale * softmax scale multiplies
        # the fp32 logits after QK.
        self.c_logit_scale = c_sm_scale_log2e * (_qd * _kd)
        if const_expr(self.traits.BODY_VARIANT == "conventional_bn64"):
            # Wave-uniform: in an SGPR the per-score FMAs read it as a scalar operand, not a VGPR splat.
            # Raw rocdl op: no stable uniform-broadcast API in FlyDSL 0.5.0.
            self.c_logit_scale = fx.Float32(
                _bitcast_f32(
                    rocdl.readfirstlane(T.i32, _bitcast_i32(self.c_logit_scale))
                )
            )

    def init_tile_bounds(self):
        traits = self.traits
        kv_tile_size = traits.BLOCK_N
        num_kv_tiles = (self.seqlen_kv_v + kv_tile_size - 1) // kv_tile_size
        if const_expr(traits.CAUSAL):
            causal_end_raw_i32 = (
                fx.Int32(self.q_start + traits.BLOCK_M) + self.delta_i32
            )
            if const_expr(traits.GQA_PACK_M):
                causal_end_raw_i32 = (
                    fx.Int32(self.q_start + traits.BLOCK_M // traits.GQA_GROUP_SIZE)
                    + self.delta_i32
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
        # Pipeline needs an EVEN tile count >= 4; extra tiles are masked. Past the sequence end they read zero
        # (num_records) or clamped pages; under causal masking the loop end can precede
        # the physical KV end, so dead tiles may read finite payload from clamped pages
        # that masking discards.
        if const_expr(traits.BODY_VARIANT == "default"):
            max_num_tiles = ((max_num_tiles + 1) // 2) * 2
            max_num_tiles = (max_num_tiles < 4).select(4, max_num_tiles)
        self.max_num_tiles = max_num_tiles
        if const_expr(traits.SPLITK and _bn64_compact_grid(traits)):
            # Even split of this q-block's tiles over the runtime count s_rt <= NUM_KV_SPLITS (grid y, S_cap);
            # bn64 takes any tile count, so splits past the end stay empty. Splits >= s_rt are dead: lo clamps to
            # the tile count, so their loop runs zero trips, and store_bn64_partial writes nothing.
            n_split = fx.Int32(self.kv_splits_rt)
            if const_expr(traits.SPLIT_TILE):
                # This tile's own count, capped by the launch's S_cap (kv_splits_rt).
                n_split = _split_tile_s_dev(
                    traits, max_num_tiles, self.split_tot, n_split
                )
            self.split_n = n_split
            self.split_live = self.split_idx < n_split
            tiles_i32 = fx.Int32(max_num_tiles)
            chunk = (tiles_i32 + n_split - fx.Int32(1)) // n_split
            lo = self.split_idx * chunk
            hi = lo + chunk
            lo = (lo < tiles_i32).select(lo, tiles_i32)
            hi = (hi < tiles_i32).select(hi, tiles_i32)
            split_t0 = fx.Index(lo)
            split_t_end = fx.Index(hi)
            self.split_nonempty = None
        elif const_expr(traits.SPLITK):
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

        if const_expr(traits.VARLEN or (traits.CAUSAL and traits.CROSS_SEQLEN)):
            active = None
            if const_expr(traits.VARLEN):
                active = self.q_start < self.seqlen_q_v
            if const_expr(traits.CAUSAL and traits.CROSS_SEQLEN):
                in_mask = causal_end_raw_i32 > fx.Int32(0)
                active = in_mask if active is None else (active & in_mask)
            split_t_end = active.select(split_t_end, split_t0)

        self.split_t0 = split_t0
        self.split_t_end = split_t_end
        if const_expr(_bn64_compact_grid(traits)):
            # An empty segment keeps page 0: tile 0's unconditional DMA then has an in-range base.
            if const_expr(traits.SPLITK):
                # A split's first tile is t0, not tile 0; the clamp keeps an empty split on page entry 0.
                self.page0 = self.page_id_smem(split_t0)
            else:
                self.page0 = (fx.Int32(split_t_end) > fx.Int32(0)).select(
                    self.page0_raw, fx.Int32(0)
                )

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

    def ws_store_i32(self, i32_val, elem_index):
        fx.memref_store_vec(
            Vec.from_elements([fx.Int32(i32_val)], fx.Int32), self.ws_store_reg_32
        )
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

    def k_rows_permuted(self):
        """Shuffled bn64 K sits chunk-major in LDS with its rows permuted (operand_layouts.k_row_permutation)."""
        return (
            self.traits.BODY_VARIANT == "conventional_bn64" and self.traits.K_SHUFFLED
        )

    def score_mask_columns(self):
        """(lane-half column offset, per-pair column thresholds) of a 32-key strip of QK's scores."""
        if const_expr(self.k_rows_permuted()):
            lane_off, cols = probability_mask_columns()
            return lane_off, [
                (cols[2 * p], cols[2 * p + 1]) for p in range(len(cols) // 2)
            ]
        return 4, _causal_pair_thresholds(False)

    def k_buf_base(self, buf_id):
        traits = self.traits
        if const_expr(isinstance(buf_id, int)):
            return traits.DUALWAVE_SWP_K_BUF_BASE[buf_id]
        return buf_id * traits.DUALWAVE_SWP_KV_PER_BUFFER

    def buffer_load_128(self, elem_index):
        return _buffer_load_128(
            elem_index, self.load_atom_128, self.q_div, self.v4i32_type
        )

    def buffer_load_lds_128(self, src_div, lds_byte_addr, src_elem, soffset_elems):
        _buffer_load_lds_128(
            src_div,
            lds_byte_addr,
            src_elem,
            soffset_elems,
            _dma_atom=self.dma_atom,
            _lds_ptr_ty=self.lds_ptr_ty,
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
        if const_expr(self.traits.GQA_PACK_M):
            # Packed row r reads token q_start + r // G at head q_head_idx + r % G.
            return (
                (self.q_tok_base + token_idx) * self.stride_q_n_v
                + self.ctx_ref.q_head_row * self.traits.HEAD_DIM
                + col
            )
        return (
            (self.q_tok_base + token_idx) * self.stride_q_n_v
            + self.q_head_idx * self.traits.HEAD_DIM
            + col
        )

    def global_idx_o(self, token_idx, col):
        """Element index into O, which is HEAD_DIM_V wide (not HEAD_DIM)."""
        if const_expr(self.traits.GQA_PACK_M):
            return (
                (self.q_tok_base + token_idx) * self.stride_o_n_v
                + self.ctx_ref.q_head_row * self.traits.HEAD_DIM_V
                + col
            )
        return (
            (self.q_tok_base + token_idx) * self.stride_o_n_v
            + self.q_head_idx * self.traits.HEAD_DIM_V
            + col
        )

    def read_i32x8_lds(self, base_ptr, byte_row, half_stride=16):
        vec_ty = Vec.make_type(4, fx.Int32)
        ptr_ty = fx.PointerType.get(
            fx.Int8.ir_type, fx.AddressSpace.Shared, alignment=16
        )
        base_ptr = fx.recast_iter(ptr_ty, base_ptr)
        halves = []
        for h in range_constexpr(2):
            p = fx.add_offset(base_ptr, fx.Int32(byte_row + h * half_stride))
            halves.append(fx.ptr_load(p, result_type=vec_ty))
        return halves[0].shuffle(halves[1], [0, 1, 2, 3, 4, 5, 6, 7]).ir_value()
