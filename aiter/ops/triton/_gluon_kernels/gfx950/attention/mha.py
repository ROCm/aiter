##############################################################################
# MIT License
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All Rights Reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
##############################################################################

"""Gluon MHA forward for gfx950 (CDNA4).

One kernel, `_attn_fwd`, covers bf16/fp16/fp32 and fp8 (e4m3); causal, sliding-window
and varlen attention; an optional PE slice; and padded head dims.  Top to bottom:

1. Layout helpers (constexpr): the padded LDS layouts K^T / V are staged in, the
   global->LDS async-copy address layouts, `kv_async_copy_ok` (the host calls it
   too), and `_head_slices` (a padded head dim issued as two power-of-two slices).
2. Aggregates:
   - `MhaConfig`: compile-time shape of a launch -- tiles, head slices, dtype,
     layouts.
   - `KVStage`: double-buffered LDS staging of K (+PE) and V, with its copies and
     reads.
   - `KeyMask`: per-row inputs of the element masks (causal, ragged K, window).
   - `ScoresOut`: where `return_scores` writes P.
3. Per-tile math: `_attn_qk` (Q@K^T and masks), `_attn_softmax_pv` /
   `_attn_softmax_pv_fp8` (online softmax and P@V), and the pipeline's pieces
   (`_dot_qk`, `_dot_pv`, `_sc_vec1`, `_sc_vec2`).
4. Two loops over the key blocks of one M-block:
   - `_attn_fwd_inner`: one tile at a time; applies any mask.
   - `_attn_fwd_pipelined`: the rotated four-cluster pipeline; unmasked blocks
     only, at least `_MIN_PIPE_BLOCKS` of them.
5. `_attn_fwd`: per M-block, set up, split the key range (`_classify_k_blocks`)
   into window-edge, full and masked blocks, run the full ones through the
   pipeline when there are enough and the rest through `_attn_fwd_inner`, then
   normalize and store.
6. `_get_config` and `_get_m16_config` (host): the tile for a shape on 32x32 and on
   16x16 MFMAs, from DEFAULT.json.
7. `_attn_fwd_m16`: a second entry, on 16x16 MFMAs, for bf16 and fp16.  It has its own
   softmax and shares the rest.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import warp_pipeline_stage
from triton.experimental.gluon.language.amd.cdna4 import async_copy as cdna4_async
from triton.language import PropagateNan
from triton.language.core import _aggregate as aggregate

from aiter.ops.triton._triton_kernels.common.pid_preprocessing import remap_xcd
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr
from aiter.ops.triton.utils.common_utils import strip_annotate
from aiter.ops.triton.utils.config_utils import load_config_json, resolve_config_dir

# ---------------------------------------------------------------------------
# 1. Layout helpers
# ---------------------------------------------------------------------------


@gluon.constexpr_function
def _bits(n):
    """log2 of a power of two."""
    return n.bit_length() - 1


@gluon.constexpr_function
def _contig_strided(rows, cols, contig_dim):
    """(extent along the contiguous axis, extent along the strided axis)."""
    return (rows, cols) if contig_dim == 0 else (cols, rows)


@gluon.constexpr_function
def _kv_lds_params(elem_bits):
    """(padding interval, K^T pad, V pad), in elements, of the K/V staging tiles.

    16-bit: a 1 KB interval, the AMD backend's own padding granularity.  e4m3
    (chosen with the LDS counters): a 1 KB interval too -- at 512 elements the
    async copy's lowering declines the destination -- and a 16-element K^T pad.
    K^T is read with ds_read_b128, so its pad must stay a multiple of 16 bytes.
    """
    if elem_bits == 8:
        return 1024, 16, 32
    return 512, 8, 32


@gluon.constexpr_function
def _padded_staggered_layout(rows, cols, contig_dim, pad, interval):
    """Row-staggered padded shared layout for a K^T or V staging tile.

    Both tiles are written along their contiguous axis and read across it, which
    is conflict free only when consecutive strided-axis entries land far apart.
    The bases put the contiguous axis in the low bits, then the *high* bits of the
    strided index (the stagger), then its low bits.
    """
    c, r = _contig_strided(rows, cols, contig_dim)

    def base(cv, rv):
        return [cv, rv] if contig_dim == 0 else [rv, cv]

    rows_per_interval = max(interval // c, 1)
    split = max(r // rows_per_interval, 1)
    bases = [base(1 << i, 0) for i in range(_bits(c))]
    bases += [base(0, split << i) for i in range(_bits(rows_per_interval))]
    bases += [base(0, 1 << i) for i in range(_bits(split))]
    return gl.PaddedSharedLayout([[interval, pad]], bases, [], [rows, cols])


@gluon.constexpr_function
def _staggered_layout_ok(head_dim_pow2, block_n, interval):
    """Can the staggered layout be built: power-of-two extents, and BLOCK_N (the
    strided axis of both tiles) splitting evenly across the padding intervals."""
    if head_dim_pow2 & (head_dim_pow2 - 1) or block_n & (block_n - 1):
        return False
    if head_dim_pow2 < 16 or block_n < 16:
        return False
    return block_n % max(interval // head_dim_pow2, 1) == 0


@gluon.constexpr_function
def _make_kv_shared_layouts(head_dim_pow2, block_n, elem_bits):
    """(K^T, V) LDS layouts: `[head_dim, BLOCK_N]` and its transpose."""
    interval, k_pad, v_pad = _kv_lds_params(elem_bits)
    return (
        _padded_staggered_layout(head_dim_pow2, block_n, 0, k_pad, interval),
        _padded_staggered_layout(block_n, head_dim_pow2, 1, v_pad, interval),
    )


# Bits per lane the global->LDS copy's lowering accepts, widest first: 128 is a
# `*_dwordx4` per lane, 32 a plain `dword` (4x the instructions, 1/4 the alignment).
_ASYNC_COPY_BITS = (128, 32)


@gluon.constexpr_function
def _async_copy_lane_rows(rows, cols, contig_dim, interval):
    """(first strided-axis bit the copy's lanes take, strided bits left to them).

    The lanes must write consecutive LDS addresses, and the staggered destination
    stores the strided axis from bit `log2(split)` upward.
    """
    c, r = _contig_strided(rows, cols, contig_dim)
    split = max(r // max(interval // c, 1), 1)
    return _bits(split), _bits(r) - _bits(split)


@gluon.constexpr_function
def _async_copy_vec(
    rows,
    cols,
    contig_dim,
    num_warps,
    elem_bits,
    stride_align,
    interval,
    warp_size=64,
):
    """Elements per lane an async copy of this tile can move, or 0 if none can.

    Each lane must carry 128 or 32 bits aligned to their width (`stride_align` is
    the alignment the host verified, in elements), and the LDS writes must
    coalesce against the padded destination.
    """
    c, r = _contig_strided(rows, cols, contig_dim)
    n_threads = num_warps * warp_size
    if (rows * cols) % n_threads != 0:
        return 0
    per_lane = rows * cols // n_threads
    _, lane_rows = _async_copy_lane_rows(rows, cols, contig_dim, interval)
    for bits in _ASYNC_COPY_BITS:
        vec = bits // elem_bits
        if vec < 1 or vec > per_lane or vec > c or vec > stride_align:
            continue
        if (c // vec) > warp_size:
            continue
        r_lane_bits = _bits(warp_size) - _bits(c // vec)
        if r_lane_bits > lane_rows:
            continue
        if _bits(r) < _bits(num_warps) + r_lane_bits:
            continue
        return vec
    return 0


@gluon.constexpr_function
def _async_copy_layout(rows, cols, contig_dim, num_warps, vec, interval, warp_size=64):
    """Address layout for an async copy of a `[rows, cols]` tile.

    `vec` contiguous elements per lane; the rest of the contiguous axis across
    lanes, then the strided bits the destination stores next; the remaining
    strided bits across warps, then registers.
    """
    c, r = _contig_strided(rows, cols, contig_dim)

    def base(cv, rv):
        return [cv, rv] if contig_dim == 0 else [rv, cv]

    c_lane_bits = _bits(c // vec)
    c_reg_bits = _bits(c) - c_lane_bits
    r_warp_bits = _bits(num_warps)
    r_lane_bits = _bits(warp_size) - c_lane_bits
    r_lane_lo, _ = _async_copy_lane_rows(rows, cols, contig_dim, interval)
    r_rest = [
        i for i in range(_bits(r)) if not r_lane_lo <= i < r_lane_lo + r_lane_bits
    ]

    reg = [base(1 << i, 0) for i in range(c_reg_bits)]
    reg += [base(0, 1 << i) for i in r_rest[r_warp_bits:]]
    lane = [base(1 << (c_reg_bits + i), 0) for i in range(c_lane_bits)]
    lane += [base(0, 1 << (r_lane_lo + i)) for i in range(r_lane_bits)]
    warp = [base(0, 1 << i) for i in r_rest[:r_warp_bits]]
    return gl.DistributedLinearLayout(
        reg_bases=reg,
        lane_bases=lane,
        warp_bases=warp,
        block_bases=[],
        shape=[rows, cols],
    )


@gluon.constexpr_function
def _async_copy_ok(head_dim_pow2, block_n, num_warps, elem_bits, stride_align):
    """Can both the K^T and the V tile be async-copied, at one vector width?

    `stride_align` is 0 when the host could not verify any alignment (a K/V whose
    last axis is not contiguous), which disqualifies.
    """
    if elem_bits not in (8, 16, 32):
        return False
    interval = _kv_lds_params(elem_bits)[0]
    if not _staggered_layout_ok(head_dim_pow2, block_n, interval):
        return False
    vec = _async_copy_vec(
        head_dim_pow2, block_n, 0, num_warps, elem_bits, stride_align, interval
    )
    if vec == 0:
        return False
    return (
        _async_copy_vec(
            block_n, head_dim_pow2, 1, num_warps, elem_bits, stride_align, interval
        )
        == vec
    )


@gluon.constexpr_function
def kv_async_copy_ok(
    head_dim_pow2, pe_head_dim, block_n, num_warps, elem_bits, stride_align
):
    """Can every K/V tile (and the PE slice) of this launch be async-copied?  The
    kernel has no other way to stage K/V; the host makes K/V contiguous when not."""
    return _async_copy_ok(
        head_dim_pow2, block_n, num_warps, elem_bits, stride_align
    ) and (
        pe_head_dim == 0
        or _async_copy_ok(pe_head_dim, block_n, num_warps, elem_bits, stride_align)
    )


@gluon.constexpr_function
def _kv_async_copy_layouts(head_dim_pow2, block_n, num_warps, elem_bits, stride_align):
    """(K^T, V) async-copy address layouts."""
    interval = _kv_lds_params(elem_bits)[0]
    vec = _async_copy_vec(
        head_dim_pow2, block_n, 0, num_warps, elem_bits, stride_align, interval
    )
    return (
        _async_copy_layout(head_dim_pow2, block_n, 0, num_warps, vec, interval),
        _async_copy_layout(block_n, head_dim_pow2, 1, num_warps, vec, interval),
    )


@gluon.constexpr_function
def _make_load_layout(block_dmodel, load_vec, num_warps, transposed, lanes=64):
    """Blocked layout for one tile load."""
    warp_elems = lanes * load_vec
    if transposed:
        return gl.BlockedLayout(
            [load_vec, 1],
            [block_dmodel // load_vec, warp_elems // block_dmodel],
            [1, num_warps],
            [0, 1],
        )
    return gl.BlockedLayout(
        [1, load_vec],
        [warp_elems // block_dmodel, block_dmodel // load_vec],
        [num_warps, 1],
        [1, 0],
    )


@gluon.constexpr_function
def head_split(head_dim, head_dim_pow2, min_hi):
    """Width of the upper slice when a padded head dim is issued as
    `[0, pow2 / 2)` plus a power-of-two `[pow2 / 2, +hi)`, or 0 when that saves
    nothing.  `min_hi` is the MFMA's narrowest operand on that side: 16 for the
    Q@K^T contraction, 32 for the P@V output."""
    if head_dim == head_dim_pow2:
        return 0
    lo = head_dim_pow2 // 2
    hi = max(1 << (head_dim - lo - 1).bit_length(), min_hi)
    return hi if lo + hi < head_dim_pow2 else 0


@gluon.constexpr_function
def _head_slices(head_dim, head_dim_pow2, has_pe, is_fp8, mfma_m=32):
    """`(D_LO, D_HI_QK, D_HI_PV)`: how the head dim is issued.

    A padded head (96 -> 128) wastes part of every MFMA on padding.  When it saves
    work it is issued as a lower slice plus a narrow upper one: on the Q@K^T side
    a second MFMA chain (never with PE, which is that chain already), on the P@V
    side a second accumulator `acc2` (only when Q@K^T splits too).  K and V stay
    one padded LDS tile; slices are sub-views.  fp8 never splits.  With no split,
    `D_LO` is the whole padded width.
    """
    # A 16x16 MFMA contracts 32 at a time.
    min_qk = 16 if mfma_m == 32 else 32
    hi_qk = 0 if has_pe or is_fp8 else head_split(head_dim, head_dim_pow2, min_qk)
    if hi_qk == 0:
        return head_dim_pow2, 0, 0
    return head_dim_pow2 // 2, hi_qk, head_split(head_dim, head_dim_pow2, mfma_m)


# ---------------------------------------------------------------------------
# 2. Aggregates
# ---------------------------------------------------------------------------


@aggregate
@strip_annotate
class MhaConfig:
    """Compile-time shape of one launch, and the layouts derived from it."""

    BLOCK_M: gl.constexpr
    BLOCK_N: gl.constexpr
    BLOCK_DMODEL: gl.constexpr  # real head dim of V (and of Q / K without PE)
    BLOCK_DMODEL_POW2: gl.constexpr
    BLOCK_DMODEL_PE: gl.constexpr  # 0, or the PE slice's width
    HAS_PE: gl.constexpr
    PADDED_HEAD: gl.constexpr
    D_LO: gl.constexpr  # `_head_slices`
    D_HI_QK: gl.constexpr
    D_HI_PV: gl.constexpr
    HAS_PE_DOT: gl.constexpr  # a second Q@K^T chain: PE, or a split head
    IS_FP8: gl.constexpr
    SCALE_ON_Q: gl.constexpr  # qk_scale folded into Q once (bf16)
    RETURN_SCORES: gl.constexpr
    MFMA_M: gl.constexpr  # MFMA rows and columns: 32, or 16 in `_attn_fwd_m16`
    ZERO_ORIGIN: gl.constexpr  # 16x16: softmax without a row max
    LAZY_THRESHOLD: gl.constexpr
    P_LIFT: gl.constexpr  # fp8: see `_FP8_P_LIFT`; 0.0 otherwise
    DTYPE: gl.constexpr  # K/V element type; also P's for P@V
    NUM_WARPS: gl.constexpr
    BUF_DEPTH: gl.constexpr  # LDS slots per staged tile
    LOAD_VEC: gl.constexpr  # elements per lane of a Q load (16 B)
    mfma: gl.constexpr
    dotQ: gl.constexpr
    dotK: gl.constexpr
    dotP: gl.constexpr
    dotV: gl.constexpr
    p_scale: gl.constexpr  # fp8: layout of P@V's e8m0 A-scale, see `_FP8_P_LIFT`
    kt_shared: gl.constexpr
    v_shared: gl.constexpr
    kpe_shared: gl.constexpr
    kt_async: gl.constexpr
    v_async: gl.constexpr
    kpe_async: gl.constexpr

    @gluon.constexpr_function
    def __init__(
        self,
        BLOCK_M,
        BLOCK_N,
        BLOCK_DMODEL,
        BLOCK_DMODEL_POW2,
        BLOCK_DMODEL_PE,
        IS_FP8,
        SCALE_ON_Q,
        RETURN_SCORES,
        LAZY_THRESHOLD,
        DTYPE,
        KV_STRIDE_ALIGN,
        NUM_WARPS,
        MFMA_M=32,
        ZERO_ORIGIN=False,
    ):
        has_pe = BLOCK_DMODEL_PE > 0
        d_lo, d_hi_qk, d_hi_pv = _head_slices(
            BLOCK_DMODEL, BLOCK_DMODEL_POW2, has_pe, IS_FP8, MFMA_M
        )
        elem_bits = DTYPE.primitive_bitwidth
        if MFMA_M == 16:
            mfma_k = 32
            tiles_m = BLOCK_M // (NUM_WARPS * 16)
        else:
            mfma_k = 64 if IS_FP8 else (2 if elem_bits == 32 else 16)
            tiles_m = 1
        mfma = gl.amd.AMDMFMALayout(
            version=4,
            instr_shape=[MFMA_M, MFMA_M, mfma_k],
            transposed=True,
            warps_per_cta=[NUM_WARPS, 1],
            tiles_per_warp=[tiles_m, 1],
        )
        k_width = 16 if IS_FP8 else (1 if elem_bits == 32 else 8)
        pv_k_width = 1 if elem_bits == 32 else 4
        kt_shared, v_shared = _make_kv_shared_layouts(
            BLOCK_DMODEL_POW2, BLOCK_N, elem_bits
        )
        kt_async, v_async = _kv_async_copy_layouts(
            BLOCK_DMODEL_POW2, BLOCK_N, NUM_WARPS, elem_bits, KV_STRIDE_ALIGN
        )
        if has_pe:
            # The PE tile is staged like K^T.
            kpe_shared = _make_kv_shared_layouts(BLOCK_DMODEL_PE, BLOCK_N, elem_bits)[0]
            kpe_async = _kv_async_copy_layouts(
                BLOCK_DMODEL_PE, BLOCK_N, NUM_WARPS, elem_bits, KV_STRIDE_ALIGN
            )[0]
        else:
            kpe_shared = None
            kpe_async = None

        self.BLOCK_M = gl.constexpr(BLOCK_M)
        self.BLOCK_N = gl.constexpr(BLOCK_N)
        self.BLOCK_DMODEL = gl.constexpr(BLOCK_DMODEL)
        self.BLOCK_DMODEL_POW2 = gl.constexpr(BLOCK_DMODEL_POW2)
        self.BLOCK_DMODEL_PE = gl.constexpr(BLOCK_DMODEL_PE)
        self.HAS_PE = gl.constexpr(has_pe)
        self.PADDED_HEAD = gl.constexpr(BLOCK_DMODEL != BLOCK_DMODEL_POW2)
        self.D_LO = gl.constexpr(d_lo)
        self.D_HI_QK = gl.constexpr(d_hi_qk)
        self.D_HI_PV = gl.constexpr(d_hi_pv)
        self.HAS_PE_DOT = gl.constexpr(has_pe or d_hi_qk > 0)
        self.IS_FP8 = gl.constexpr(IS_FP8)
        self.SCALE_ON_Q = gl.constexpr(SCALE_ON_Q)
        self.RETURN_SCORES = gl.constexpr(RETURN_SCORES)
        self.MFMA_M = gl.constexpr(MFMA_M)
        self.ZERO_ORIGIN = gl.constexpr(ZERO_ORIGIN)
        self.LAZY_THRESHOLD = gl.constexpr(LAZY_THRESHOLD)
        self.P_LIFT = gl.constexpr(_FP8_P_LIFT.value if IS_FP8 else 0.0)
        self.DTYPE = gl.constexpr(DTYPE)
        self.NUM_WARPS = gl.constexpr(NUM_WARPS)
        self.BUF_DEPTH = gl.constexpr(2)
        self.LOAD_VEC = gl.constexpr(16 if IS_FP8 else 8)
        self.mfma = gl.constexpr(mfma)
        self.dotQ = gl.constexpr(
            gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=k_width)
        )
        self.dotK = gl.constexpr(
            gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=k_width)
        )
        self.dotP = gl.constexpr(
            gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=pv_k_width)
        )
        self.dotV = gl.constexpr(
            gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=pv_k_width)
        )
        self.p_scale = gl.constexpr(
            gl.amd.cdna4.get_mfma_scale_layout(self.dotP, [BLOCK_M, BLOCK_N // 32])
            if IS_FP8
            else None
        )
        self.kt_shared = gl.constexpr(kt_shared)
        self.v_shared = gl.constexpr(v_shared)
        self.kpe_shared = gl.constexpr(kpe_shared)
        self.kt_async = gl.constexpr(kt_async)
        self.v_async = gl.constexpr(v_async)
        self.kpe_async = gl.constexpr(kpe_async)


@gluon.jit
def _async_copy_tile(smem, base, offsets, mask, HAS_MASK: gl.constexpr):
    """Issue one global->LDS async copy, without closing a commit group.

    A masked lane is zero-filled by the hardware (its offset is made out of
    bounds).  Do NOT pass `other`: that takes the lowering's general path, an
    exec-mask branch plus a `ds_write` per copy, whose predicates spill on padded
    heads and drain every copy in flight.
    """
    if HAS_MASK:
        cdna4_async.buffer_load_to_shared(smem, base, offsets, mask=mask)
    else:
        cdna4_async.buffer_load_to_shared(smem, base, offsets)


@aggregate
@strip_annotate
class KVStage:
    """K (+PE) and V tiles staged global->LDS by async copy, BUF_DEPTH slots deep.

    The copy offsets are relative to a tile's base pointer, so a tile is selected
    by moving `k_base` / `v_base` and the offsets never change inside a loop.  The
    PE slice shares K's base pointer and K's commit group.
    """

    cfg: MhaConfig
    smemK: gl.shared_memory_descriptor
    smemKpe: gl.shared_memory_descriptor | gl.constexpr  # None without PE
    smemV: gl.shared_memory_descriptor
    kt_off: gl.tensor
    kpe_off: gl.tensor | gl.constexpr
    v_off: gl.tensor
    kt_off_n: gl.tensor  # the offsets' axes, for the token / head-dim masks
    kt_off_d: gl.tensor
    kpe_off_n: gl.tensor | gl.constexpr
    v_off_n: gl.tensor
    v_off_d: gl.tensor
    k_head_mask: gl.tensor | gl.constexpr  # None unless the head is padded
    v_head_mask: gl.tensor | gl.constexpr
    stride_kn: gl.tensor | gl.constexpr
    stride_vn: gl.tensor | gl.constexpr

    @gluon.jit
    def initialize(cfg, k_ptr, v_ptr, stride_kk, stride_kn, stride_vk, stride_vn):
        smemK = gl.allocate_shared_memory(
            k_ptr.dtype.element_ty,
            [cfg.BUF_DEPTH, cfg.BLOCK_DMODEL_POW2, cfg.BLOCK_N],
            cfg.kt_shared,
        )
        smemV = gl.allocate_shared_memory(
            v_ptr.dtype.element_ty,
            [cfg.BUF_DEPTH, cfg.BLOCK_N, cfg.BLOCK_DMODEL_POW2],
            cfg.v_shared,
        )
        if cfg.HAS_PE:
            smemKpe = gl.allocate_shared_memory(
                k_ptr.dtype.element_ty,
                [cfg.BUF_DEPTH, cfg.BLOCK_DMODEL_PE, cfg.BLOCK_N],
                cfg.kpe_shared,
            )
        else:
            smemKpe = None

        kt_off_d = gl.arange(
            0, cfg.BLOCK_DMODEL_POW2, layout=gl.SliceLayout(1, cfg.kt_async)
        )
        kt_off_n = gl.arange(0, cfg.BLOCK_N, layout=gl.SliceLayout(0, cfg.kt_async))
        kt_off = (kt_off_d[:, None] * stride_kk + kt_off_n[None, :] * stride_kn).to(
            gl.int32
        )
        v_off_n = gl.arange(0, cfg.BLOCK_N, layout=gl.SliceLayout(1, cfg.v_async))
        v_off_d = gl.arange(
            0, cfg.BLOCK_DMODEL_POW2, layout=gl.SliceLayout(0, cfg.v_async)
        )
        v_off = (v_off_n[:, None] * stride_vn + v_off_d[None, :] * stride_vk).to(
            gl.int32
        )
        if cfg.HAS_PE:
            # The PE slice follows the NOPE head dims of K.
            kpe_off_d = cfg.BLOCK_DMODEL + gl.arange(
                0, cfg.BLOCK_DMODEL_PE, layout=gl.SliceLayout(1, cfg.kpe_async)
            )
            kpe_off_n = gl.arange(
                0, cfg.BLOCK_N, layout=gl.SliceLayout(0, cfg.kpe_async)
            )
            kpe_off = (
                kpe_off_d[:, None] * stride_kk + kpe_off_n[None, :] * stride_kn
            ).to(gl.int32)
        else:
            kpe_off_n = None
            kpe_off = None
        if cfg.PADDED_HEAD:
            k_head_mask = kt_off_d[:, None] < cfg.BLOCK_DMODEL
            v_head_mask = v_off_d[None, :] < cfg.BLOCK_DMODEL
        else:
            k_head_mask = None
            v_head_mask = None
        return KVStage(
            cfg,
            smemK,
            smemKpe,
            smemV,
            kt_off,
            kpe_off,
            v_off,
            kt_off_n,
            kt_off_d,
            kpe_off_n,
            v_off_n,
            v_off_d,
            k_head_mask,
            v_head_mask,
            stride_kn,
            stride_vn,
        )

    @gluon.jit
    def copy(self, slot, k_base, v_base, start_n, seqlen_k, MASK_STEPS: gl.constexpr):
        """Stage one K (+PE) and one V tile into `slot`: two commit groups.

        The token mask is built on MASK_STEPS blocks only; the head-dim mask on
        every block of a padded head.  Each mask carries only the axis it
        constrains, and is broadcast against the offsets.
        """
        cfg = self.cfg
        HAS_MASK: gl.constexpr = MASK_STEPS or cfg.PADDED_HEAD
        if MASK_STEPS:
            k_mask = (start_n + self.kt_off_n)[None, :] < seqlen_k
            v_mask = (start_n + self.v_off_n)[:, None] < seqlen_k
            if cfg.PADDED_HEAD:
                k_mask = k_mask & (self.kt_off_d[:, None] < cfg.BLOCK_DMODEL)
                v_mask = v_mask & (self.v_off_d[None, :] < cfg.BLOCK_DMODEL)
        elif cfg.PADDED_HEAD:
            k_mask = self.kt_off_d[:, None] < cfg.BLOCK_DMODEL
            v_mask = self.v_off_d[None, :] < cfg.BLOCK_DMODEL
        else:
            k_mask = None
            v_mask = None

        # The PE slice is never head-padded; it only takes the token mask.
        if cfg.HAS_PE and MASK_STEPS:
            kpe_mask = (start_n + self.kpe_off_n)[None, :] < seqlen_k
        else:
            kpe_mask = None
        _async_copy_tile(self.smemK.index(slot), k_base, self.kt_off, k_mask, HAS_MASK)
        if cfg.HAS_PE:
            _async_copy_tile(
                self.smemKpe.index(slot), k_base, self.kpe_off, kpe_mask, MASK_STEPS
            )
        cdna4_async.commit_group()
        _async_copy_tile(self.smemV.index(slot), v_base, self.v_off, v_mask, HAS_MASK)
        cdna4_async.commit_group()

    @gluon.jit
    def copy_k(self, slot, k_base, tile, kt_step):
        """K (+PE) of unmasked tile `tile` into `slot`, as one commit group."""
        _async_copy_tile(
            self.smemK.index(slot),
            k_base + tile * kt_step,
            self.kt_off,
            self.k_head_mask,
            self.cfg.PADDED_HEAD,
        )
        if self.cfg.HAS_PE:
            _async_copy_tile(
                self.smemKpe.index(slot),
                k_base + tile * kt_step,
                self.kpe_off,
                None,
                False,
            )
        cdna4_async.commit_group()

    @gluon.jit
    def copy_v(self, slot, v_base, tile, v_step):
        """V of unmasked tile `tile` into `slot`, as one commit group."""
        _async_copy_tile(
            self.smemV.index(slot),
            v_base + tile * v_step,
            self.v_off,
            self.v_head_mask,
            self.cfg.PADDED_HEAD,
        )
        cdna4_async.commit_group()

    @gluon.jit
    def read_k(self, slot):
        """K^T of one staged tile, and the second Q@K^T operand: the PE tile or a
        split head's upper slice (an alias of K with neither -- a loop-carried
        value has to be a real tensor)."""
        cfg = self.cfg
        if cfg.D_HI_QK > 0:
            k = cdna4_async.load_shared_relaxed(
                self.smemK.index(slot).slice(0, cfg.D_LO, 0), cfg.dotK
            )
            k_pe = cdna4_async.load_shared_relaxed(
                self.smemK.index(slot).slice(cfg.D_LO, cfg.D_HI_QK, 0), cfg.dotK
            )
        else:
            k = cdna4_async.load_shared_relaxed(self.smemK.index(slot), cfg.dotK)
            if cfg.HAS_PE:
                k_pe = cdna4_async.load_shared_relaxed(
                    self.smemKpe.index(slot), cfg.dotK
                )
            else:
                k_pe = k
        return k, k_pe

    @gluon.jit
    def read_v(self, slot):
        """V of one staged tile: `(v, v_hi)` on a split P@V, else the whole tile
        and an alias of it."""
        cfg = self.cfg
        if cfg.D_HI_PV > 0:
            v = cdna4_async.load_shared_relaxed(
                self.smemV.index(slot).slice(0, cfg.D_LO, 1), cfg.dotV
            )
            v_hi = cdna4_async.load_shared_relaxed(
                self.smemV.index(slot).slice(cfg.D_LO, cfg.D_HI_PV, 1), cfg.dotV
            )
        else:
            v = cdna4_async.load_shared_relaxed(self.smemV.index(slot), cfg.dotV)
            v_hi = v
        return v, v_hi


@aggregate
@strip_annotate
class KeyMask:
    """Per-row inputs of the element masks: causal diagonal, ragged K end, window."""

    offs_m: gl.tensor  # query rows of this M-block
    seqlen_q: gl.tensor | gl.constexpr
    seqlen_k: gl.tensor | gl.constexpr
    n_extra_tokens: gl.tensor | gl.constexpr  # keys in the last, partial block
    window_min: gl.tensor | gl.constexpr  # lowest key per row; None without window


@aggregate
@strip_annotate
class ScoresOut:
    """Where `return_scores` writes P for one M-block (all None when off)."""

    base: gl.tensor | gl.constexpr
    offsets: gl.tensor | gl.constexpr
    row_mask: gl.tensor | gl.constexpr
    stride_n: gl.tensor | gl.constexpr

    @gluon.jit
    def store(self, p, start_n, offs_n, seqlen_k, P_LIFT: gl.constexpr):
        """Store one tile of P, without fp8's lift.  Not rescaled to the final row
        max, so it differs from a reference softmax."""
        mask = self.row_mask[:, None] & ((start_n + offs_n)[None, :] < seqlen_k)
        if P_LIFT != 0.0:
            p = p * gl.exp2(-P_LIFT)
        gl.amd.cdna4.buffer_store(
            p.to(self.base.dtype.element_ty),
            ptr=self.base + start_n * self.stride_n,
            offsets=self.offsets,
            mask=mask,
        )


# ---------------------------------------------------------------------------
# 3. Per-tile math
# ---------------------------------------------------------------------------

# How fp8 handles P (exponents in log2 units).
#
# e4m3 has 3 mantissa bits and a max of 448, so P <= 1 would lose its small
# values.
#
# Lift: P = exp2(s - m + P_LIFT), so the largest P is about 448 (P_LIFT is
# log2(448) minus a margin).  l carries the same factor, which cancels in
# acc / l; only the LSE subtracts it.
#
# Shift: m can lag below the tile max (lazy rescale) or sit far above it, so
# each row uses m + shift, shift = ceil(tile_max - m), keeping its largest P
# in 224..448.  The P@V MFMA's e8m0 A-scale and the row sum multiply by
# 2**shift, so the shift cancels.
#
# Floor: shift >= -64, so a huge m (a 1e10 sink) or a fully masked row cannot
# turn P into inf or NaN.
_FP8_P_LIFT = gl.constexpr(8.8)


@gluon.jit
def _fp8_p_shift(tile_max, m):
    """The per-row shift described at `_FP8_P_LIFT`, floor included."""
    return gl.maximum(gl.ceil(tile_max - m), -64.0)


@gluon.jit
def _fp8_p_scale(cfg, unshift):
    """`unshift = 2**shift` as the P@V e8m0 A-scale."""
    e8m0 = (unshift.to(gl.int32, bitcast=True) >> 23).to(gl.uint8)
    e8m0 = gl.convert_layout(e8m0, gl.SliceLayout(1, cfg.p_scale))
    shape: gl.constexpr = [cfg.BLOCK_M, cfg.BLOCK_N // 32]
    return gl.broadcast(e8m0[:, None], gl.zeros(shape, gl.uint8, cfg.p_scale))[0]


@gluon.jit
def _mma(a, b, acc, IS_FP8: gl.constexpr, a_scale=None):
    """One MFMA chain step: `mfma`, or e4m3 `mfma_scaled` with an optional A-scale."""
    if IS_FP8:
        return gl.amd.cdna4.mfma_scaled(a, a_scale, "e4m3", b, None, "e4m3", acc)
    else:
        return gl.amd.cdna4.mfma(a, b, acc)


@gluon.jit
def _dot_qk(cfg, q, q_pe, k, k_pe):
    """Q@K^T for one tile, the second chain (PE or split head) first."""
    qk = gl.zeros([cfg.BLOCK_M, cfg.BLOCK_N], dtype=gl.float32, layout=cfg.mfma)
    if cfg.HAS_PE_DOT:
        qk = _mma(q_pe, k_pe, qk, cfg.IS_FP8)
    return _mma(q, k, qk, cfg.IS_FP8)


@gluon.jit
def _dot_pv(cfg, p_dot, v, v_hi, acc, acc2, l_i):
    """P@V for one tile, into `acc` and, on a split P@V, `acc2`.  fp8's `p_dot`
    is a pair: P and its `_fp8_p_scale`.  16x16 adds the row sum of P to `l_i` here."""
    p_scale = None
    if cfg.IS_FP8:
        p_dot, p_scale = p_dot
    acc = _mma(p_dot, v, acc, cfg.IS_FP8, p_scale)
    if cfg.D_HI_PV > 0:
        acc2 = _mma(p_dot, v_hi, acc2, cfg.IS_FP8, p_scale)
    if cfg.MFMA_M == 16:
        l_i = _row_sum_m16(cfg, p_dot, l_i)
    return acc, acc2, l_i


@gluon.jit
def _attn_qk(
    cfg,
    km,
    q,
    k,
    q_pe,
    k_pe,
    start_n,
    offs_n,
    qk_scale,
    block_max,
    WINDOW_MASK: gl.constexpr,
    IS_CAUSAL: gl.constexpr,
    MASK_STEPS: gl.constexpr,
):
    """Masked fp32 scores of one staged key block.  fp8 leaves them unscaled: its
    softmax folds qk_scale into the exp2 FMA."""
    qk = _dot_qk(cfg, q, q_pe, k, k_pe)

    if not (cfg.SCALE_ON_Q or cfg.IS_FP8):
        qk = qk * qk_scale

    if MASK_STEPS or IS_CAUSAL or WINDOW_MASK:
        key_pos = start_n + offs_n
        mask = gl.full([cfg.BLOCK_M, cfg.BLOCK_N], True, dtype=gl.int1, layout=cfg.mfma)
        if MASK_STEPS:
            # Only the last visible block can be partial.
            bound_cond = (start_n + cfg.BLOCK_N == block_max) and (
                km.n_extra_tokens != 0
            )
            mask_partial = key_pos[None, :] < km.seqlen_k
            mask = gl.where(bound_cond, mask_partial, mask)
        if IS_CAUSAL:
            causal_boundary = key_pos + (km.seqlen_q - km.seqlen_k)
            mask = mask & (km.offs_m[:, None] >= causal_boundary[None, :])
        if WINDOW_MASK:
            mask = mask & (km.window_min[:, None] <= key_pos[None, :])
        qk = gl.where(mask, qk, float("-inf"))

    return qk


@gluon.jit
def _attn_softmax_pv(
    cfg, sd, acc, acc2, l_i, m_i, qk, v, v_hi, offs_n, start_n, seqlen_k
):
    """Online-softmax update and P@V for one key block; `qk` already scaled."""
    m_ij = gl.maximum(m_i, gl.max(qk, 1))
    p = gl.exp2(qk - m_ij[:, None])
    alpha = gl.exp2(m_i - m_ij)
    l_ij = gl.sum(p, 1)

    if cfg.RETURN_SCORES:
        sd.store(p, start_n, offs_n, seqlen_k, 0.0)

    acc = acc * alpha[:, None]
    if cfg.D_HI_PV > 0:
        acc2 = acc2 * alpha[:, None]
    p = gl.convert_layout(
        p.to(v.dtype), layout=cfg.dotP, assert_trivial=v.dtype != gl.float32
    )
    acc, acc2, l_i = _dot_pv(cfg, p, v, v_hi, acc, acc2, l_i)

    l_i = l_i * alpha + l_ij
    m_i = m_ij

    return acc, acc2, l_i, m_i


@gluon.jit
def _attn_softmax_pv_fp8(
    cfg, sd, acc, l_i, m_i, qk, v, qk_scale, offs_n, start_n, seqlen_k
):
    """`_attn_softmax_pv` for e4m3: `qk` unscaled, P as in `_FP8_P_LIFT`'s note."""
    tile_max = gl.max(qk, 1) * qk_scale
    m_ij = gl.maximum(m_i, tile_max)
    p_shift = _fp8_p_shift(tile_max, m_ij)
    p = gl.exp2(gl.fma(qk, qk_scale, cfg.P_LIFT - (m_ij + p_shift)[:, None]))
    alpha = gl.exp2(m_i - m_ij)
    unshift = gl.exp2(p_shift)
    l_ij = gl.sum(p, 1) * unshift

    if cfg.RETURN_SCORES:
        sd.store(p * unshift[:, None], start_n, offs_n, seqlen_k, cfg.P_LIFT)

    acc = acc * alpha[:, None]
    p = gl.convert_layout(
        p.to(v.dtype), layout=cfg.dotP, assert_trivial=v.dtype != gl.float32
    )
    acc = _mma(p, v, acc, True, _fp8_p_scale(cfg, unshift))
    l_i = l_i * alpha + l_ij
    return acc, l_i, m_ij


@gluon.jit
def _rescale_pack(*args):
    # One branch covers every accumulator element owned by a lane.
    n: gl.constexpr = len(args) // 2
    changed = args[n] != 1.0
    for i in gl.static_range(1, n):
        changed = changed | (args[n + i] != 1.0)
    result = args[:n]
    if changed:
        result = ()
        for i in gl.static_range(n):
            result += (args[i] * args[n + i],)
    return result


@gluon.jit
def _rescale_row(value, alpha):
    if alpha != 1.0:
        value *= alpha
    return value


@gluon.jit
def _rescale_lazy(acc, acc2, l_i, alpha, D_HI_PV: gl.constexpr):
    # map_elementwise permits a per-lane branch without block-level divergence.
    pack: gl.constexpr = acc.numel // (gl.num_warps() * 64)
    alpha_b = gl.broadcast(alpha[:, None], acc)[0]
    (acc,) = gl.map_elementwise(_rescale_pack, acc, alpha_b, pack=pack)
    if D_HI_PV > 0:
        pack2: gl.constexpr = acc2.numel // (gl.num_warps() * 64)
        alpha2 = gl.broadcast(alpha[:, None], acc2)[0]
        (acc2,) = gl.map_elementwise(_rescale_pack, acc2, alpha2, pack=pack2)
    if len(l_i.shape) == 2:  # 16x16: a tile of row sums
        packl: gl.constexpr = l_i.numel // (gl.num_warps() * 64)
        alphal = gl.broadcast(alpha[:, None], l_i)[0]
        (l_i,) = gl.map_elementwise(_rescale_pack, l_i, alphal, pack=packl)
    else:
        l_i = gl.map_elementwise(_rescale_row, l_i, alpha)
    return acc, acc2, l_i


@gluon.jit
def _split_columns(x):
    half: gl.constexpr = x.shape[1] // 2
    return (
        gl.amd.slice(x, [x.shape[0], half], [0, 0]),
        gl.amd.slice(x, [x.shape[0], half], [0, half]),
    )


@gluon.jit
def _join_columns(x, y):
    shape: gl.constexpr = [x.shape[0], x.shape[1] + y.shape[1]]
    joined = gl.join(x, y).permute(0, 2, 1).reshape(shape)
    return gl.convert_layout(joined, x.type.layout, assert_trivial=True)


@gluon.jit
def _softmax_exp(qk, m, qk_scale, SCALE_ON_Q: gl.constexpr, P_LIFT: gl.constexpr):
    if SCALE_ON_Q:
        return gl.exp2(qk - m[:, None])
    return gl.exp2(gl.fma(qk, qk_scale, P_LIFT - m[:, None]))


_NAN_ALL = gl.constexpr(PropagateNan.ALL)


@gluon.jit
def _nan_max(a, b):
    return gl.maximum(a, b, propagate_nan=_NAN_ALL)


@gluon.jit
def _sc_vec1_m32(cfg, qk, m_run, qk_scale):
    """Compute the row max and five eighths of the softmax numerator."""
    # The NaN-propagating max lowers to v_maximum3 alone; the default one also
    # emits canonicalizing v_max copies inside the dot cluster.
    if cfg.SCALE_ON_Q:
        tile_max = gl.reduce(qk, 1, _nan_max)
    else:
        tile_max = gl.reduce(qk, 1, _nan_max) * qk_scale
    if cfg.IS_FP8:
        # The shift's -64 floor, on the tile max (m_new >= m_run is unchanged).
        tile_max = gl.maximum(tile_max, m_run - 64.0)
    m_new = gl.maximum(m_run, tile_max, propagate_nan=_NAN_ALL)
    if cfg.LAZY_THRESHOLD > 0:
        m_new = gl.where(m_new - m_run > cfg.LAZY_THRESHOLD, m_new, m_run)
    m_exp = m_new
    if cfg.IS_FP8:
        p_shift = gl.ceil(tile_max - m_new)
        m_exp = m_new + p_shift
    if cfg.LAZY_THRESHOLD > 0 and qk.shape[1] >= 64:
        q_lo, q_hi = _split_columns(qk)
        q_a, q_b = _split_columns(q_hi)
        q4, q5 = _split_columns(q_a)
        q6, q7 = _split_columns(q_b)
        p_lo = _softmax_exp(q_lo, m_exp, qk_scale, cfg.SCALE_ON_Q, cfg.P_LIFT)
        p4 = _softmax_exp(q4, m_exp, qk_scale, cfg.SCALE_ON_Q, cfg.P_LIFT)
        p = (p_lo, p4, q5, q6, q7, m_new)
    else:
        p = _softmax_exp(qk, m_exp, qk_scale, cfg.SCALE_ON_Q, cfg.P_LIFT)
    if cfg.IS_FP8:
        p = (p, p_shift)
    alpha = gl.exp2(m_run - m_new)
    return m_new, p, alpha


@gluon.jit
def _sc_vec2_m32(cfg, acc, acc2, l_i, p, alpha, qk_scale):
    """Finish the numerator, update the sum, and prepare the PV operand."""
    if cfg.IS_FP8:
        p, p_shift = p
    if cfg.LAZY_THRESHOLD > 0 and cfg.BLOCK_N >= 64:
        # Carrying m rather than m + shift reuses the loop's running max register.
        p_lo, p4, q5, q6, q7, m = p
        if cfg.IS_FP8:
            m = m + p_shift
        p5 = _softmax_exp(q5, m, qk_scale, cfg.SCALE_ON_Q, cfg.P_LIFT)
        p6 = _softmax_exp(q6, m, qk_scale, cfg.SCALE_ON_Q, cfg.P_LIFT)
        p7 = _softmax_exp(q7, m, qk_scale, cfg.SCALE_ON_Q, cfg.P_LIFT)
        p = _join_columns(
            p_lo, _join_columns(_join_columns(p4, p5), _join_columns(p6, p7))
        )
    if cfg.LAZY_THRESHOLD == 0:
        acc *= alpha[:, None]
        if cfg.D_HI_PV > 0:
            acc2 *= alpha[:, None]
        l_i *= alpha
    if cfg.IS_FP8:
        unshift = gl.exp2(p_shift)
        l_i += gl.sum(p, axis=1) * unshift
        p_dot = (
            gl.convert_layout(p.to(cfg.DTYPE), cfg.dotP),
            _fp8_p_scale(cfg, unshift),
        )
    else:
        l_i += gl.sum(p, axis=1)
        p_dot = gl.convert_layout(p.to(cfg.DTYPE), cfg.dotP)
    return acc, acc2, l_i, p_dot


@gluon.jit
def _sc_vec1(cfg, qk, m_run, qk_scale):
    if cfg.MFMA_M == 16:
        res = _sc_vec1_m16(cfg, qk, m_run, qk_scale)
    else:
        res = _sc_vec1_m32(cfg, qk, m_run, qk_scale)
    return res


@gluon.jit
def _sc_vec2(cfg, acc, acc2, l_i, p, alpha, qk_scale):
    if cfg.MFMA_M == 16:
        p_dot = _sc_vec2_m16(cfg, p, qk_scale)
        res = acc, acc2, l_i, p_dot
    else:
        res = _sc_vec2_m32(cfg, acc, acc2, l_i, p, alpha, qk_scale)
    return res


# ---------------------------------------------------------------------------
# 4. K loops
# ---------------------------------------------------------------------------


@gluon.jit
def _attn_fwd_inner(
    cfg,
    kv,
    sd,
    km,
    acc,
    acc2,
    l_i,
    m_i,
    q,
    q_pe,
    k_base,
    v_base,
    block_min,
    block_max,
    qk_scale,
    WINDOW_MASK: gl.constexpr = False,
    IS_CAUSAL: gl.constexpr = False,
    MASK_STEPS: gl.constexpr = False,
):
    """Key blocks `[block_min, block_max)` one tile at a time, any mask applied.

    The copy of tile i+1 is in flight while tile i computes.  `acc2` is the
    split-head P@V accumulator (an alias of `acc` without one); fp8 passes it
    through.
    """
    if MASK_STEPS or IS_CAUSAL or WINDOW_MASK or cfg.RETURN_SCORES:
        offs_n = gl.arange(0, cfg.BLOCK_N, layout=gl.SliceLayout(0, cfg.mfma))
    else:
        offs_n = None

    n_iter = (block_max - block_min) // cfg.BLOCK_N

    kv.copy(0, k_base, v_base, block_min, km.seqlen_k, MASK_STEPS)

    for i in range(n_iter):
        start_n = block_min + i * cfg.BLOCK_N

        cur = i % cfg.BUF_DEPTH
        nxt = cfg.BUF_DEPTH - 1 - cur
        # Clamped: the last iteration restages a tile nobody reads, which is
        # cheaper than a branch and keeps `wait_group` at a fixed depth.
        nxt_i = min(i + 1, n_iter - 1)
        kv.copy(
            nxt,
            k_base + nxt_i * cfg.BLOCK_N * kv.stride_kn,
            v_base + nxt_i * cfg.BLOCK_N * kv.stride_vn,
            block_min + nxt_i * cfg.BLOCK_N,
            km.seqlen_k,
            MASK_STEPS,
        )
        cdna4_async.wait_group(2)  # this tile's K and V; the prefetch stays in flight
        k, k_pe = kv.read_k(cur)
        v, v_hi = kv.read_v(cur)
        qk = _attn_qk(
            cfg,
            km,
            q,
            k,
            q_pe,
            k_pe,
            start_n,
            offs_n,
            qk_scale,
            block_max,
            WINDOW_MASK,
            IS_CAUSAL,
            MASK_STEPS,
        )
        if cfg.IS_FP8:
            acc, l_i, m_i = _attn_softmax_pv_fp8(
                cfg, sd, acc, l_i, m_i, qk, v, qk_scale, offs_n, start_n, km.seqlen_k
            )
        elif cfg.MFMA_M == 16:
            acc, acc2, l_i, m_i = _attn_softmax_pv_m16(
                cfg, acc, acc2, l_i, m_i, qk, v, v_hi
            )
        else:
            acc, acc2, l_i, m_i = _attn_softmax_pv(
                cfg, sd, acc, acc2, l_i, m_i, qk, v, v_hi, offs_n, start_n, km.seqlen_k
            )

        # WAR: this tile's LDS reads against the copy that next overwrites the slot.
        gl.barrier()

    cdna4_async.wait_group(0)

    return acc, acc2, l_i, m_i


# The rotated four-cluster pipeline.  One tile's work is cut into four clusters
# that alternate matrix and memory work, and the two waves of a SIMD run one
# cluster apart, so the softmax issues in the shadow of the other wave's MFMAs:
#
#   dot1   Q@K^T for tile j+1     VEC2 for tile j    (finish exp2, sum, P downcast)
#   mem1   read V[j] from LDS     async-copy K[j+3] -> LDS
#   dot2   P@V for tile j         VEC1 for tile j+1  (row max, exp2 burst)
#   mem2   read K[j+2] from LDS   async-copy V[j+2] -> LDS, lazy rescale
#
# The pipeline has a three-tile prologue and drain; below this many tiles they
# overlap and the stage barriers no longer order an LDS slot's read before the
# copy that overwrites it.  A correctness bound, not a tuning knob.
_MIN_PIPE_BLOCKS = gl.constexpr(8)


@gluon.jit
def _attn_fwd_pipelined(
    cfg, kv, acc, acc2, l_i, m_i, q, q_pe, k_base, v_base, n_full_blocks, qk_scale
):
    """Unmasked key tiles `[0, n_full_blocks)` through the rotated pipeline.

    Every tile is addressed as an offset from `k_base` / `v_base`, so no address
    VALU runs inside the loop.  The PE slice rides in its K tile's commit group:
    every `wait_group` count below is in commit groups.
    """
    kt_step = cfg.BLOCK_N * kv.stride_kn
    v_step = cfg.BLOCK_N * kv.stride_vn

    # Prologue: tile 0's QK and VEC1, K[1] in registers; K[0..2] and V[0..1]
    # staged.  Commit order K0, V0, K1, K2, V1 leaves {K2, V1} pending, the loop's
    # entry state.  K[2] reuses slot 0 once tile 0 is read -- hence the barrier.
    kv.copy_k(0, k_base, 0, kt_step)
    kv.copy_v(0, v_base, 0, v_step)
    kv.copy_k(1, k_base, 1, kt_step)

    cdna4_async.wait_group(2)  # K[0] has landed
    kt0, kpe0 = kv.read_k(0)
    qk = _dot_qk(cfg, q, q_pe, kt0, kpe0)
    m_run, p_c, alpha_c = _sc_vec1(cfg, qk, m_i, qk_scale)

    gl.barrier()  # WAR: tile 0's read against K[2]'s write into slot 0
    kv.copy_k(0, k_base, 2, kt_step)
    cdna4_async.wait_group(1)  # K[1] has landed
    kt_dot, kpe_dot = kv.read_k(1)
    kv.copy_v(1, v_base, 1, v_step)
    if cfg.LAZY_THRESHOLD > 0:
        acc, acc2, l_i = _rescale_lazy(acc, acc2, l_i, alpha_c, cfg.D_HI_PV)
    if cfg.MFMA_M == 16:
        # WAR: K[1]'s read against K[3]'s write into slot 1.  LLVM can sink the read
        # into the first dot1, while the other wave of the SIMD is one cluster ahead.
        gl.barrier()

    # Main loop, unrolled 2x: over a pair of tiles the slots swap back, so every
    # slot index is a compile-time constant.
    pairs = (n_full_blocks - 3) // 2
    for pair in range(pairs):
        # Tile blk reads slot cur and refills K into slot 1 - cur.
        for cur in gl.static_range(cfg.BUF_DEPTH):
            blk = pair * 2 + cur
            with warp_pipeline_stage("dot1"):
                qk = _dot_qk(cfg, q, q_pe, kt_dot, kpe_dot)
                acc, acc2, l_i, p_dot = _sc_vec2(
                    cfg, acc, acc2, l_i, p_c, alpha_c, qk_scale
                )
            cdna4_async.wait_group(1)
            with warp_pipeline_stage("mem1"):
                v_dot, v_hi = kv.read_v(cur)
                kv.copy_k(1 - cur, k_base, blk + 3, kt_step)
            with warp_pipeline_stage("dot2"):
                acc, acc2, l_i = _dot_pv(cfg, p_dot, v_dot, v_hi, acc, acc2, l_i)
                m_run, p_c, alpha_c = _sc_vec1(cfg, qk, m_run, qk_scale)
            cdna4_async.wait_group(1)
            with warp_pipeline_stage("mem2"):
                kt_dot, kpe_dot = kv.read_k(cur)
                kv.copy_v(cur, v_base, blk + 2, v_step)
                if cfg.LAZY_THRESHOLD > 0:
                    acc, acc2, l_i = _rescale_lazy(acc, acc2, l_i, alpha_c, cfg.D_HI_PV)

    # An odd count leaves one tile over, always in slots 0/1.
    if (n_full_blocks - 3) % 2 == 1:
        blk = pairs * 2
        with warp_pipeline_stage("dot1"):
            qk = _dot_qk(cfg, q, q_pe, kt_dot, kpe_dot)
            acc, acc2, l_i, p_dot = _sc_vec2(
                cfg, acc, acc2, l_i, p_c, alpha_c, qk_scale
            )
        cdna4_async.wait_group(1)
        with warp_pipeline_stage("mem1"):
            v_dot, v_hi = kv.read_v(0)
            kv.copy_k(1, k_base, blk + 3, kt_step)
        with warp_pipeline_stage("dot2"):
            acc, acc2, l_i = _dot_pv(cfg, p_dot, v_dot, v_hi, acc, acc2, l_i)
            m_run, p_c, alpha_c = _sc_vec1(cfg, qk, m_run, qk_scale)
        cdna4_async.wait_group(1)
        with warp_pipeline_stage("mem2"):
            kt_dot, kpe_dot = kv.read_k(0)
            kv.copy_v(0, v_base, blk + 2, v_step)
            if cfg.LAZY_THRESHOLD > 0:
                acc, acc2, l_i = _rescale_lazy(acc, acc2, l_i, alpha_c, cfg.D_HI_PV)

    # Drain: the last three tiles, with nothing left to prefetch.
    nm3 = n_full_blocks - 3
    nm2 = n_full_blocks - 2
    nm1 = n_full_blocks - 1
    s_nm3 = (nm3 % cfg.BUF_DEPTH).to(gl.int32)
    s_nm2 = (nm2 % cfg.BUF_DEPTH).to(gl.int32)
    s_nm1 = (nm1 % cfg.BUF_DEPTH).to(gl.int32)

    qk = _dot_qk(cfg, q, q_pe, kt_dot, kpe_dot)
    cdna4_async.wait_group(2)
    v_dot, v_hi = kv.read_v(s_nm3)
    acc, acc2, l_i, p_dot = _sc_vec2(cfg, acc, acc2, l_i, p_c, alpha_c, qk_scale)
    acc, acc2, l_i = _dot_pv(cfg, p_dot, v_dot, v_hi, acc, acc2, l_i)
    m_run, p_c, alpha_c = _sc_vec1(cfg, qk, m_run, qk_scale)
    if cfg.LAZY_THRESHOLD > 0:
        acc, acc2, l_i = _rescale_lazy(acc, acc2, l_i, alpha_c, cfg.D_HI_PV)
    gl.barrier()  # WAR: tile n-3's V read against V[n-1]'s write into that slot
    kv.copy_v(s_nm1, v_base, nm1, v_step)
    cdna4_async.wait_group(2)
    kt_dot, kpe_dot = kv.read_k(s_nm1)

    qk = _dot_qk(cfg, q, q_pe, kt_dot, kpe_dot)
    cdna4_async.wait_group(1)
    v_dot, v_hi = kv.read_v(s_nm2)
    acc, acc2, l_i, p_dot = _sc_vec2(cfg, acc, acc2, l_i, p_c, alpha_c, qk_scale)
    acc, acc2, l_i = _dot_pv(cfg, p_dot, v_dot, v_hi, acc, acc2, l_i)
    m_run, p_c, alpha_c = _sc_vec1(cfg, qk, m_run, qk_scale)
    if cfg.LAZY_THRESHOLD > 0:
        acc, acc2, l_i = _rescale_lazy(acc, acc2, l_i, alpha_c, cfg.D_HI_PV)

    cdna4_async.wait_group(0)
    v_dot, v_hi = kv.read_v(s_nm1)
    acc, acc2, l_i, p_dot = _sc_vec2(cfg, acc, acc2, l_i, p_c, alpha_c, qk_scale)
    acc, acc2, l_i = _dot_pv(cfg, p_dot, v_dot, v_hi, acc, acc2, l_i)

    return acc, acc2, l_i, m_run


# ---------------------------------------------------------------------------
# 5. Kernel
# ---------------------------------------------------------------------------


@gluon.jit
def _stride(s, INT64: gl.constexpr):
    """A stride as int64 when INT64, so base-pointer arithmetic cannot overflow on
    huge tensors; per-tile offsets stay int32."""
    if INT64:
        s = gl.cast(s, gl.int64)
    return s


@gluon.jit
def _remap_xcd(
    NUM_BLOCKS_M,
    BATCH,
    NUM_Q_HEADS: gl.constexpr,
    NUM_XCD: gl.constexpr,
    IS_CAUSAL: gl.constexpr,
):
    """program id -> (batch, q head, M-block): q heads spread across XCDs, and
    causal M-blocks in reverse so the longest rows start first."""
    pid = gl.program_id(axis=0)
    off_q_head = pid % NUM_Q_HEADS
    off_q_head = remap_xcd(off_q_head, NUM_Q_HEADS, NUM_XCD)
    start_m = (pid // NUM_Q_HEADS) % NUM_BLOCKS_M
    off_z = pid // (NUM_Q_HEADS * NUM_BLOCKS_M) % BATCH
    if IS_CAUSAL:
        start_m = NUM_BLOCKS_M - 1 - start_m
    return off_z, off_q_head, start_m


@gluon.jit
def _rows(cfg, start_m):
    """This M-block's query rows, in the MFMA row layout.  Rebuilt at each use
    rather than kept: a value live across the pipelined K loop gets spilled."""
    return start_m * cfg.BLOCK_M + gl.arange(
        0, cfg.BLOCK_M, layout=gl.SliceLayout(1, cfg.mfma)
    )


@gluon.jit
def _load_q(
    cfg,
    q_ptr,
    off_z,
    qh_off,
    cu_seqlens_q_start,
    start_m,
    seqlen_q,
    stride_qz,
    stride_qm,
    stride_qk,
    qk_scale,
    NUM_Q_HEADS: gl.constexpr,
):
    """Q of one M-block in its MFMA operand layout, and the second Q@K^T operand
    (the PE slice or a split head's upper slice).  With SCALE_ON_Q both are
    pre-scaled by qk_scale (one extra rounding of Q)."""
    qBlockedLayout: gl.constexpr = _make_load_layout(
        cfg.D_LO, cfg.LOAD_VEC, cfg.NUM_WARPS, transposed=False
    )
    # Unsplit, this equals the output store's layout, so the compiler would merge
    # (CSE) the two identical row aranges and keep Q's live, and spilled, across
    # the K loop.  The linear form maps lanes the same but is a distinct type.
    qLoadLayout: gl.constexpr = (
        gl.to_linear_layout(qBlockedLayout, [cfg.BLOCK_M, cfg.D_LO])
        if cfg.D_LO == cfg.BLOCK_DMODEL_POW2
        else qBlockedLayout
    )
    offs_qm = gl.arange(0, cfg.BLOCK_M, layout=gl.SliceLayout(1, qLoadLayout))
    offs_qd = gl.arange(0, cfg.D_LO, layout=gl.SliceLayout(0, qLoadLayout))
    q_base = (
        q_ptr
        + off_z * stride_qz
        + qh_off
        + cu_seqlens_q_start * stride_qm
        + start_m * cfg.BLOCK_M * stride_qm
    )
    q_offsets = (offs_qm[:, None] * stride_qm + offs_qd[None, :] * stride_qk).to(
        gl.int32
    )
    q_mask = (start_m * cfg.BLOCK_M + offs_qm)[:, None] < seqlen_q
    if cfg.PADDED_HEAD and cfg.D_HI_QK == 0:
        # (A split head's lower slice is all real head dim.)
        q_mask = q_mask & (offs_qd[None, :] < cfg.BLOCK_DMODEL)
    # Stream Q (.cg) when one Q block spans at least one full head.
    if cfg.BLOCK_M >= NUM_Q_HEADS:
        q_cache_mod: gl.constexpr = ".cg"
    else:
        q_cache_mod: gl.constexpr = ""
    q = gl.amd.cdna4.buffer_load(
        ptr=q_base, offsets=q_offsets, mask=q_mask, other=0.0, cache=q_cache_mod
    )
    if cfg.SCALE_ON_Q and cfg.D_HI_QK == 0:
        q = (q.to(gl.float32) * qk_scale).to(q_ptr.dtype.element_ty)
    q = gl.convert_layout(q, layout=cfg.dotQ)

    if cfg.HAS_PE:
        # The PE slice follows the NOPE head dims of Q and K.
        qPeLoadLayout: gl.constexpr = _make_load_layout(
            cfg.BLOCK_DMODEL_PE, cfg.LOAD_VEC, cfg.NUM_WARPS, transposed=False
        )
        offs_qpm = gl.arange(0, cfg.BLOCK_M, layout=gl.SliceLayout(1, qPeLoadLayout))
        offs_qpd = cfg.BLOCK_DMODEL + gl.arange(
            0, cfg.BLOCK_DMODEL_PE, layout=gl.SliceLayout(0, qPeLoadLayout)
        )
        q_pe_offsets = (
            offs_qpm[:, None] * stride_qm + offs_qpd[None, :] * stride_qk
        ).to(gl.int32)
        q_pe_mask = (start_m * cfg.BLOCK_M + offs_qpm)[:, None] < seqlen_q
        q_pe = gl.amd.cdna4.buffer_load(
            ptr=q_base,
            offsets=q_pe_offsets,
            mask=q_pe_mask,
            other=0.0,
            cache=q_cache_mod,
        )
        q_pe = gl.convert_layout(q_pe, layout=cfg.dotQ)
    elif cfg.D_HI_QK > 0:
        # A split head's upper slice `[D_LO, D_LO + D_HI_QK)`, head-dim masked.
        qHiLoadLayout: gl.constexpr = _make_load_layout(
            cfg.D_HI_QK, cfg.LOAD_VEC, cfg.NUM_WARPS, transposed=False
        )
        offs_qhm = gl.arange(0, cfg.BLOCK_M, layout=gl.SliceLayout(1, qHiLoadLayout))
        offs_qhd = cfg.D_LO + gl.arange(
            0, cfg.D_HI_QK, layout=gl.SliceLayout(0, qHiLoadLayout)
        )
        q_hi_offsets = (
            offs_qhm[:, None] * stride_qm + offs_qhd[None, :] * stride_qk
        ).to(gl.int32)
        q_hi_mask = ((start_m * cfg.BLOCK_M + offs_qhm)[:, None] < seqlen_q) & (
            offs_qhd[None, :] < cfg.BLOCK_DMODEL
        )
        q_hi = gl.amd.cdna4.buffer_load(
            ptr=q_base,
            offsets=q_hi_offsets,
            mask=q_hi_mask,
            other=0.0,
            cache=q_cache_mod,
        )
        q_pe = gl.convert_layout(q_hi, layout=cfg.dotQ)
    else:
        q_pe = q  # unused; a returned value has to be a tensor
    if cfg.SCALE_ON_Q and cfg.D_HI_QK > 0:
        # Both slices loaded first, then scaled: ~2% faster at short sequences.
        q = (q.to(gl.float32) * qk_scale).to(q_ptr.dtype.element_ty)
    if cfg.SCALE_ON_Q and cfg.HAS_PE_DOT:
        q_pe = (q_pe.to(gl.float32) * qk_scale).to(q_ptr.dtype.element_ty)
    return q, q_pe


@gluon.jit
def _classify_k_blocks(
    start_m,
    seqlen_q,
    seqlen_k,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    IS_CAUSAL: gl.constexpr,
    SLIDING_WINDOW: gl.constexpr,
):
    """Split this M-block's key range into, in order: `skipped_blocks` left of the
    window, `window_blocks` cut by its edge, `n_full_blocks` with no mask, and
    `masked_blocks` on the causal diagonal / ragged K end.

    Returns `(n_blocks, n_extra_tokens, skipped_blocks, window_blocks,
    masked_blocks, n_full_blocks)`; `n_blocks <= 0` is a causal M-block that sees
    no key.
    """
    n_blocks = gl.cdiv(seqlen_k, BLOCK_N)
    if IS_CAUSAL:
        n_blocks_causal = gl.cdiv(
            (start_m + 1) * BLOCK_M + seqlen_k - seqlen_q, BLOCK_N
        )
        n_blocks = min(n_blocks, n_blocks_causal)

    n_extra_tokens = 0
    if seqlen_k < BLOCK_N:
        n_extra_tokens = BLOCK_N - seqlen_k
    elif seqlen_k % BLOCK_N:
        n_extra_tokens = seqlen_k % BLOCK_N
    padded_block_k = n_extra_tokens != 0
    is_modulo_mn = (not padded_block_k) and (seqlen_q % BLOCK_M == 0)

    skipped_blocks = 0
    if SLIDING_WINDOW >= 0:
        window_start_n = start_m * BLOCK_M + seqlen_k - seqlen_q - SLIDING_WINDOW
        skipped_blocks = min(max(window_start_n, 0) // BLOCK_N, n_blocks)

    if IS_CAUSAL:
        # BLOCK_M // BLOCK_N diagonal blocks, one more when the lengths differ
        # (capped below).
        masked_blocks = BLOCK_M // BLOCK_N + (not is_modulo_mn)
    else:
        masked_blocks = padded_block_k

    visible_blocks = n_blocks - skipped_blocks
    masked_blocks = min(masked_blocks, visible_blocks)

    # The window's lower edge is a diagonal: it cuts only the blocks left of the
    # last row's bound; the rest of a windowed row is dense.
    window_blocks = 0
    if SLIDING_WINDOW >= 0:
        window_full_n = window_start_n + BLOCK_M - 1
        window_blocks = gl.cdiv(max(window_full_n, 0), BLOCK_N) - skipped_blocks
        window_blocks = min(max(window_blocks, 0), visible_blocks - masked_blocks)
    n_full_blocks = visible_blocks - masked_blocks - window_blocks
    return (
        n_blocks,
        n_extra_tokens,
        skipped_blocks,
        window_blocks,
        masked_blocks,
        n_full_blocks,
    )


@gluon.jit
def _store_out(
    acc,
    o_base,
    row0,
    seqlen_q,
    stride_om,
    stride_on,
    COL0: gl.constexpr,
    WIDTH: gl.constexpr,
    BLOCK_DMODEL_OUT: gl.constexpr,
    BLOCK_M: gl.constexpr,
    LOAD_VEC: gl.constexpr,
    num_warps: gl.constexpr,
):
    """Store output columns `[COL0, COL0 + WIDTH)` of one M-block, dropping rows
    past `seqlen_q` and columns past the caller's head dim."""
    storeLayout: gl.constexpr = _make_load_layout(
        WIDTH, LOAD_VEC, num_warps, transposed=False
    )
    out = gl.convert_layout(acc.to(o_base.dtype.element_ty), layout=storeLayout)

    offs_rm = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, storeLayout))
    offs_od = COL0 + gl.arange(0, WIDTH, layout=gl.SliceLayout(0, storeLayout))
    o_offsets = (offs_rm[:, None] * stride_om + offs_od[None, :] * stride_on).to(
        gl.int32
    )

    out_mask = gl.full([BLOCK_M, 1], True, dtype=gl.int1, layout=storeLayout)
    if row0 + BLOCK_M > seqlen_q:
        out_mask = out_mask & ((row0 + offs_rm)[:, None] < seqlen_q)
    if COL0 + WIDTH > BLOCK_DMODEL_OUT:
        out_mask = out_mask & (offs_od[None, :] < BLOCK_DMODEL_OUT)
    gl.amd.cdna4.buffer_store(out, ptr=o_base, offsets=o_offsets, mask=out_mask)


_attn_fwd_repr = make_kernel_repr(
    "_attn_fwd_gluon",
    [
        "IS_CAUSAL",
        "NUM_Q_HEADS",
        "NUM_K_HEADS",
        "BLOCK_M",
        "BLOCK_N",
        "BLOCK_DMODEL",
        "RETURN_SCORES",
        "HEAD_STRIDE_ALIGN",
        "IS_FP8",
        "VARLEN",
        "NUM_XCD",
        "USE_INT64_STRIDES",
        "ENABLE_SINK",
        "SLIDING_WINDOW",
        "LAZY_RESCALE_THRESHOLD",
    ],
)


@gluon.jit(repr=_attn_fwd_repr)
def _attn_fwd(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    softmax_lse_ptr,
    s_dmask_ptr,
    descale_q_ptr,
    descale_k_ptr,
    descale_v_ptr,
    sink_ptr,
    sm_scale,
    cu_seqlens_q,
    cu_seqlens_k,
    SEQLEN_Q,
    SEQLEN_K,
    stride_qz_in,
    stride_qh_in,
    stride_qm_in,
    stride_qk_in,
    stride_kz_in,
    stride_kh_in,
    stride_kn_in,
    stride_kk_in,
    stride_vz_in,
    stride_vh_in,
    stride_vn_in,
    stride_vk_in,
    stride_oz_in,
    stride_oh_in,
    stride_om_in,
    stride_on_in,
    stride_lse_z_in,
    stride_lse_h_in,
    stride_lse_m_in,
    stride_sd_z_in,
    stride_sd_h_in,
    stride_sd_m_in,
    stride_sd_n_in,
    stride_descale_q_z_in,
    stride_descale_k_z_in,
    stride_descale_v_z_in,
    NUM_Q_HEADS: gl.constexpr,
    NUM_K_HEADS: gl.constexpr,
    IS_CAUSAL: gl.constexpr,
    VARLEN: gl.constexpr,
    BATCH,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_DMODEL: gl.constexpr,
    BLOCK_DMODEL_POW2: gl.constexpr,
    BLOCK_DMODEL_PE: gl.constexpr,  # zero, or a power of 2 >= 16
    BLOCK_DMODEL_OUT: gl.constexpr,
    NUM_XCD: gl.constexpr,
    USE_INT64_STRIDES: gl.constexpr,
    IS_FP8: gl.constexpr,
    FP8_MAX: gl.constexpr,
    ENABLE_SINK: gl.constexpr,
    SLIDING_WINDOW: gl.constexpr,
    RETURN_SCORES: gl.constexpr,
    HEAD_STRIDE_ALIGN: gl.constexpr,
    KV_STRIDE_ALIGN: gl.constexpr = 1,
    SCALE_ON_Q: gl.constexpr = False,
    LAZY_RESCALE_THRESHOLD: gl.constexpr = 0.0,
    num_warps: gl.constexpr = 4,
):
    cfg = MhaConfig(
        BLOCK_M,
        BLOCK_N,
        BLOCK_DMODEL,
        BLOCK_DMODEL_POW2,
        BLOCK_DMODEL_PE,
        IS_FP8,
        SCALE_ON_Q,
        RETURN_SCORES,
        LAZY_RESCALE_THRESHOLD,
        k_ptr.dtype.element_ty,
        KV_STRIDE_ALIGN,
        num_warps,
    )
    # The host checks the same predicate and makes K/V contiguous when it fails.
    gl.static_assert(
        kv_async_copy_ok(
            BLOCK_DMODEL_POW2,
            BLOCK_DMODEL_PE,
            BLOCK_N,
            num_warps,
            k_ptr.dtype.element_ty.primitive_bitwidth,
            KV_STRIDE_ALIGN,
        ),
        "K/V cannot be async-copied for this tile; the host must make K/V contiguous",
    )
    RCP_LN2: gl.constexpr = 1.4426950408889634
    PADDED_HEAD_OUT: gl.constexpr = BLOCK_DMODEL_OUT != BLOCK_DMODEL_POW2
    STORE_VEC: gl.constexpr = 8  # 16 B of the 16-bit output
    D_LO: gl.constexpr = cfg.D_LO
    D_HI_PV: gl.constexpr = cfg.D_HI_PV
    ACC_WIDTH: gl.constexpr = D_LO if D_HI_PV > 0 else BLOCK_DMODEL_POW2

    INT64: gl.constexpr = USE_INT64_STRIDES
    stride_qz = _stride(stride_qz_in, INT64)
    stride_qh = _stride(stride_qh_in, INT64)
    stride_qm = _stride(stride_qm_in, INT64)
    stride_qk = _stride(stride_qk_in, INT64)
    stride_kz = _stride(stride_kz_in, INT64)
    stride_kh = _stride(stride_kh_in, INT64)
    stride_kn = _stride(stride_kn_in, INT64)
    stride_kk = _stride(stride_kk_in, INT64)
    stride_vz = _stride(stride_vz_in, INT64)
    stride_vh = _stride(stride_vh_in, INT64)
    stride_vn = _stride(stride_vn_in, INT64)
    stride_vk = _stride(stride_vk_in, INT64)
    stride_descale_q_z = _stride(stride_descale_q_z_in, INT64)
    stride_descale_k_z = _stride(stride_descale_k_z_in, INT64)
    stride_descale_v_z = _stride(stride_descale_v_z_in, INT64)
    stride_oz = _stride(stride_oz_in, INT64)
    stride_oh = _stride(stride_oh_in, INT64)
    stride_om = _stride(stride_om_in, INT64)
    stride_on = _stride(stride_on_in, INT64)
    stride_lse_z = _stride(stride_lse_z_in, INT64)
    stride_lse_h = _stride(stride_lse_h_in, INT64)
    stride_lse_m = _stride(stride_lse_m_in, INT64)
    stride_sd_z = _stride(stride_sd_z_in, INT64)
    stride_sd_h = _stride(stride_sd_h_in, INT64)
    stride_sd_m = _stride(stride_sd_m_in, INT64)
    stride_sd_n = _stride(stride_sd_n_in, INT64)

    # The async copy only lowers when it can prove each lane's chunk is aligned to
    # its own size, and every K/V stride reaches that chunk's address.  Triton
    # infers alignment only for multiples of 16 elements (a padded head of 40 is
    # 16-byte aligned but misses it), so state what the host measured.
    if KV_STRIDE_ALIGN > 1:
        stride_kz = gl.multiple_of(stride_kz, KV_STRIDE_ALIGN)
        stride_kh = gl.multiple_of(stride_kh, KV_STRIDE_ALIGN)
        stride_kn = gl.multiple_of(stride_kn, KV_STRIDE_ALIGN)
        stride_vz = gl.multiple_of(stride_vz, KV_STRIDE_ALIGN)
        stride_vh = gl.multiple_of(stride_vh, KV_STRIDE_ALIGN)
        stride_vn = gl.multiple_of(stride_vn, KV_STRIDE_ALIGN)

    # SEQLEN_Q is the max query length, so the grid matches in varlen mode too.
    NUM_BLOCKS_M = gl.cdiv(SEQLEN_Q, BLOCK_M)
    off_z, off_q_head, start_m = _remap_xcd(
        NUM_BLOCKS_M, BATCH, NUM_Q_HEADS, NUM_XCD, IS_CAUSAL
    )

    # varlen: lengths from cu_seqlens, and the batch strides are 0.
    if VARLEN:
        cu_seqlens_q_start = gl.load(cu_seqlens_q + off_z)
        seqlen_q = gl.load(cu_seqlens_q + off_z + 1) - cu_seqlens_q_start
        if start_m * BLOCK_M >= seqlen_q:
            return
        cu_seqlens_k_start = gl.load(cu_seqlens_k + off_z)
        seqlen_k = gl.load(cu_seqlens_k + off_z + 1) - cu_seqlens_k_start
    else:
        cu_seqlens_q_start = 0
        cu_seqlens_k_start = 0
        seqlen_q = SEQLEN_Q
        seqlen_k = SEQLEN_K

    grp_sz: gl.constexpr = NUM_Q_HEADS // NUM_K_HEADS
    off_k_head = off_q_head // grp_sz

    if IS_FP8:
        descale_q = gl.load(descale_q_ptr + off_z * stride_descale_q_z + off_q_head)
        descale_k = gl.load(descale_k_ptr + off_z * stride_descale_k_z + off_k_head)
        descale_v = gl.load(descale_v_ptr + off_z * stride_descale_v_z + off_k_head)

    # HEAD_STRIDE_ALIGN: largest power of two (up to 16 B) dividing every head stride.
    qh_off = off_q_head * stride_qh
    kh_off = off_k_head * stride_kh
    vh_off = off_k_head * stride_vh
    if HEAD_STRIDE_ALIGN > 1:
        qh_off = gl.multiple_of(qh_off, HEAD_STRIDE_ALIGN)
        kh_off = gl.multiple_of(kh_off, HEAD_STRIDE_ALIGN)
        vh_off = gl.multiple_of(vh_off, HEAD_STRIDE_ALIGN)

    if IS_FP8:
        # Q stays e4m3 and the scale (with both descales) rides the softmax.  Kept
        # positive so a masked -inf * scale stays -inf.
        qk_scale = gl.maximum(sm_scale * RCP_LN2 * descale_q * descale_k, 1.0e-30)
    else:
        qk_scale = sm_scale * RCP_LN2

    q, q_pe = _load_q(
        cfg,
        q_ptr,
        off_z,
        qh_off,
        cu_seqlens_q_start,
        start_m,
        seqlen_q,
        stride_qz,
        stride_qm,
        stride_qk,
        qk_scale,
        NUM_Q_HEADS,
    )

    k_base = k_ptr + off_z * stride_kz + kh_off + cu_seqlens_k_start * stride_kn

    v_base = v_ptr + off_z * stride_vz + vh_off + cu_seqlens_k_start * stride_vn

    kv = KVStage.initialize(
        cfg, k_ptr, v_ptr, stride_kk, stride_kn, stride_vk, stride_vn
    )

    # Online-softmax state.  A sliding window can mask whole rows of a block; a
    # finite initial max keeps exp2(m_old - m_new) at 1 there instead of NaN.
    if ENABLE_SINK:
        # An fma with +0, not a product: fp fusion would contract a bare product
        # into the first tile's exp2(m_old - m_new), whose alpha is then 2 to the
        # product's rounding error instead of 1 -- 0 for a sink of 1e10, and l = 0.
        sink = gl.load(sink_ptr + off_q_head).to(gl.float32)
        m_i_init = gl.fma(sink, RCP_LN2, 0.0)
    elif SLIDING_WINDOW >= 0:
        m_i_init = -1.0e30
    else:
        m_i_init = float("-inf")

    m_i = gl.full(
        [BLOCK_M], m_i_init, dtype=gl.float32, layout=gl.SliceLayout(1, cfg.mfma)
    )
    if IS_FP8:
        # l carries P's lift, and so does its initial 1.0 (the sink's term).
        l_init = gl.exp2(cfg.P_LIFT)
    else:
        l_init = 1.0
    l_i = gl.full(
        [BLOCK_M], l_init, dtype=gl.float32, layout=gl.SliceLayout(1, cfg.mfma)
    )
    acc = gl.zeros([BLOCK_M, ACC_WIDTH], dtype=gl.float32, layout=cfg.mfma)
    if D_HI_PV > 0:
        acc2 = gl.zeros([BLOCK_M, D_HI_PV], dtype=gl.float32, layout=cfg.mfma)
    else:
        acc2 = acc  # never touched without a split P@V

    # Lowest key each row may attend; like the causal mask, bottom-right aligned.
    if SLIDING_WINDOW >= 0:
        offs_m = _rows(cfg, start_m)
        window_min = offs_m + (seqlen_k - seqlen_q - SLIDING_WINDOW)
    else:
        window_min = None

    if softmax_lse_ptr is not None:
        lse_base = (
            softmax_lse_ptr
            + off_z * stride_lse_z
            + off_q_head * stride_lse_h
            + cu_seqlens_q_start * stride_lse_m
            + start_m * BLOCK_M * stride_lse_m
        )
    else:
        lse_base = None

    if s_dmask_ptr is not None:
        sd_base = (
            s_dmask_ptr
            + off_z * stride_sd_z
            + off_q_head * stride_sd_h
            + start_m * BLOCK_M * stride_sd_m
        )
        offs_sd_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, cfg.mfma))
        offs_sd_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, cfg.mfma))
        sd_offsets = (
            offs_sd_m[:, None] * stride_sd_m + offs_sd_n[None, :] * stride_sd_n
        ).to(gl.int32)
        sd = ScoresOut(
            sd_base,
            sd_offsets,
            _rows(cfg, start_m) < seqlen_q,
            stride_sd_n,
        )
    else:
        sd = ScoresOut(None, None, None, stride_sd_n)

    # The K loop's register allocation shifts with where the epilogue's scalars are
    # computed -- measured at 0.3-1.2% of kernel time -- so this pointer, the empty
    # causal block's store and the causal indices below each keep the form their
    # dtype's loop was tuned with, although the two forms are equivalent.
    if IS_FP8:
        o_base = (
            o_ptr
            + off_z * stride_oz
            + off_q_head * stride_oh
            + cu_seqlens_q_start * stride_om
            + start_m * BLOCK_M * stride_om
        )

    (
        n_blocks,
        n_extra_tokens,
        skipped_blocks,
        window_blocks,
        masked_blocks,
        n_full_blocks,
    ) = _classify_k_blocks(
        start_m, seqlen_q, seqlen_k, BLOCK_M, BLOCK_N, IS_CAUSAL, SLIDING_WINDOW
    )
    if IS_CAUSAL:  # noqa: SIM102
        if n_blocks <= 0:
            # A causal M-block that sees no key: zero output, zero LSE.
            if IS_FP8:
                # Built in _store_out's layout: converting from the MFMA layout
                # would stage an fp32 tile through LDS beside the K/V buffers.
                zeros = gl.zeros(
                    [BLOCK_M, BLOCK_DMODEL_POW2],
                    dtype=gl.float32,
                    layout=_make_load_layout(
                        BLOCK_DMODEL_POW2, STORE_VEC, num_warps, False
                    ),
                )
                _store_out(
                    zeros,
                    o_base,
                    start_m * BLOCK_M,
                    seqlen_q,
                    stride_om,
                    stride_on,
                    0,
                    BLOCK_DMODEL_POW2,
                    BLOCK_DMODEL_OUT,
                    BLOCK_M,
                    STORE_VEC,
                    num_warps,
                )
            else:  # see the note at o_base
                storeLayout: gl.constexpr = _make_load_layout(
                    BLOCK_DMODEL_POW2, STORE_VEC, num_warps, transposed=False
                )
                offs_od = gl.arange(
                    0, BLOCK_DMODEL_POW2, layout=gl.SliceLayout(0, storeLayout)
                )
                offs_rm = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, storeLayout))
                offs_om = start_m * BLOCK_M + offs_rm
                o_base = (
                    o_ptr
                    + off_z * stride_oz
                    + off_q_head * stride_oh
                    + cu_seqlens_q_start * stride_om
                    + start_m * BLOCK_M * stride_om
                )
                o_offsets = (
                    offs_rm[:, None] * stride_om + offs_od[None, :] * stride_on
                ).to(gl.int32)
                zeros = gl.zeros(
                    [BLOCK_M, BLOCK_DMODEL_POW2],
                    dtype=o_ptr.dtype.element_ty,
                    layout=storeLayout,
                )
                o_mask = offs_om[:, None] < seqlen_q
                if PADDED_HEAD_OUT:
                    o_mask = o_mask & (offs_od[None, :] < BLOCK_DMODEL_OUT)
                gl.amd.cdna4.buffer_store(
                    zeros, ptr=o_base, offsets=o_offsets, mask=o_mask
                )

            if softmax_lse_ptr is not None:
                lse = gl.zeros(
                    [BLOCK_M], dtype=gl.float32, layout=gl.SliceLayout(1, cfg.mfma)
                )
                offs_lse = (
                    gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, cfg.mfma))
                    * stride_lse_m
                ).to(gl.int32)
                gl.amd.cdna4.buffer_store(
                    lse,
                    ptr=lse_base,
                    offsets=offs_lse,
                    mask=_rows(cfg, start_m) < seqlen_q,
                )
            return

    block_min = skipped_blocks * BLOCK_N
    block_max = n_blocks * BLOCK_N

    # Window-edge blocks.
    if SLIDING_WINDOW >= 0:
        k_base += skipped_blocks * BLOCK_N * stride_kn
        v_base += skipped_blocks * BLOCK_N * stride_vn
        if window_blocks > 0:
            km = KeyMask(
                _rows(cfg, start_m),
                seqlen_q,
                seqlen_k,
                n_extra_tokens,
                window_min,
            )
            acc, acc2, l_i, m_i = _attn_fwd_inner(
                cfg,
                kv,
                sd,
                km,
                acc,
                acc2,
                l_i,
                m_i,
                q,
                q_pe,
                k_base,
                v_base,
                block_min,
                block_min + window_blocks * BLOCK_N,
                qk_scale,
                WINDOW_MASK=True,
            )
            k_base += window_blocks * BLOCK_N * stride_kn
            v_base += window_blocks * BLOCK_N * stride_vn
            block_min = block_min + window_blocks * BLOCK_N

    # Full blocks take the pipeline when there are enough of them -- checked per
    # workgroup, since causal M-blocks see different counts.  Not with returned
    # scores, and the PE slice only with 8 waves: its extra MFMA chain in dot1 needs
    # a second wave of this workgroup to overlap with (at 4 waves, PE 192/128, the
    # pipeline measured slower than the one-tile loop).
    PE_IN_PIPELINE: gl.constexpr = num_warps >= 8
    FAST_PATH: gl.constexpr = (not RETURN_SCORES) and (PE_IN_PIPELINE or not cfg.HAS_PE)

    pipelined = False
    if FAST_PATH:  # noqa: SIM102
        if n_full_blocks >= _MIN_PIPE_BLOCKS:
            pipelined = True
            acc, acc2, l_i, m_i = _attn_fwd_pipelined(
                cfg,
                kv,
                acc,
                acc2,
                l_i,
                m_i,
                q,
                q_pe,
                k_base,
                v_base,
                n_full_blocks,
                qk_scale,
            )
            block_min = block_min + n_full_blocks * BLOCK_N
            block_max = n_blocks * BLOCK_N
            gl.barrier()  # WAR: the pipeline's last LDS reads vs. the next copies

    km = KeyMask(
        _rows(cfg, start_m),
        seqlen_q,
        seqlen_k,
        n_extra_tokens,
        window_min,
    )
    if (not pipelined) and n_full_blocks > 0:
        block_max = block_min + n_full_blocks * BLOCK_N
        acc, acc2, l_i, m_i = _attn_fwd_inner(
            cfg,
            kv,
            sd,
            km,
            acc,
            acc2,
            l_i,
            m_i,
            q,
            q_pe,
            k_base,
            v_base,
            block_min,
            block_max,
            qk_scale,
        )
        block_min = block_max
        block_max = n_blocks * BLOCK_N

    # Masked blocks: the causal diagonal and the ragged end of K.
    if masked_blocks > 0:
        k_base += n_full_blocks * BLOCK_N * stride_kn
        v_base += n_full_blocks * BLOCK_N * stride_vn
        acc, acc2, l_i, m_i = _attn_fwd_inner(
            cfg,
            kv,
            sd,
            km,
            acc,
            acc2,
            l_i,
            m_i,
            q,
            q_pe,
            k_base,
            v_base,
            block_min,
            block_max,
            qk_scale,
            WINDOW_MASK=SLIDING_WINDOW >= 0,
            IS_CAUSAL=IS_CAUSAL,
            MASK_STEPS=True,
        )

    # Normalize: one reciprocal per row, then a multiply (a full IEEE divide is
    # several VALU ops per element).  fp8: the lift cancels in acc / l, and
    # descale_v is applied here, once.
    if IS_FP8:
        l_recip = descale_v / l_i
    else:
        l_recip = 1.0 / l_i
    acc = acc * l_recip[:, None]
    if D_HI_PV > 0:
        acc2 = acc2 * l_recip[:, None]

    offs_m = _rows(cfg, start_m)
    # Rows before the causal start (seqlen_q > seqlen_k) saw only -inf scores and
    # hold NaN; zero them.  (Two equivalent orders: see the note at o_base.)
    if IS_FP8:
        causal_start_idx = seqlen_q - seqlen_k
        start_m_idx = start_m * BLOCK_M
        end_m_idx = start_m_idx + BLOCK_M
    else:
        end_m_idx = (start_m + 1) * BLOCK_M
        start_m_idx = start_m * BLOCK_M
        causal_start_idx = seqlen_q - seqlen_k
    if IS_CAUSAL:  # noqa: SIM102
        if (causal_start_idx > start_m_idx) and (causal_start_idx < end_m_idx):
            row_ok = (offs_m >= causal_start_idx)[:, None]
            acc = gl.where(row_ok, acc, 0.0)
            if D_HI_PV > 0:
                acc2 = gl.where(row_ok, acc2, 0.0)

    if softmax_lse_ptr is not None:
        LN2: gl.constexpr = 0.6931471824645996
        softmax_lse = m_i + gl.log2(l_i)  # base 2
        if IS_FP8:
            softmax_lse = softmax_lse - cfg.P_LIFT
        softmax_lse = softmax_lse * LN2
        if IS_CAUSAL:
            softmax_lse = gl.where(offs_m < causal_start_idx, 0.0, softmax_lse)
        offs_lse = (
            gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, cfg.mfma)) * stride_lse_m
        ).to(gl.int32)
        gl.amd.cdna4.buffer_store(
            softmax_lse, ptr=lse_base, offsets=offs_lse, mask=offs_m < seqlen_q
        )

    if IS_FP8:
        # Stored straight from the MFMA layout (4 consecutive columns per lane, a
        # 16 B store): converting would stage the fp32 tile through LDS and cap a CU
        # at one workgroup.
        offs_od = gl.arange(0, BLOCK_DMODEL_POW2, layout=gl.SliceLayout(0, cfg.mfma))
        o_offsets = (
            (offs_m - start_m_idx)[:, None] * stride_om + offs_od[None, :] * stride_on
        ).to(gl.int32)
        o_mask = (offs_m < seqlen_q)[:, None]
        if PADDED_HEAD_OUT:
            o_mask = o_mask & (offs_od[None, :] < BLOCK_DMODEL_OUT)
        gl.amd.cdna4.buffer_store(
            acc.to(o_ptr.dtype.element_ty), ptr=o_base, offsets=o_offsets, mask=o_mask
        )
    elif D_HI_PV > 0:
        # A split head stores its two slices side by side.
        o_base = (
            o_ptr
            + off_z * stride_oz
            + off_q_head * stride_oh
            + cu_seqlens_q_start * stride_om
            + start_m * BLOCK_M * stride_om
        )
        _store_out(
            acc,
            o_base,
            start_m_idx,
            seqlen_q,
            stride_om,
            stride_on,
            0,
            D_LO,
            BLOCK_DMODEL_OUT,
            BLOCK_M,
            STORE_VEC,
            num_warps,
        )
        _store_out(
            acc2,
            o_base,
            start_m_idx,
            seqlen_q,
            stride_om,
            stride_on,
            D_LO,
            D_HI_PV,
            BLOCK_DMODEL_OUT,
            BLOCK_M,
            STORE_VEC,
            num_warps,
        )
    else:
        out = acc.to(o_ptr.dtype.element_ty)

        storeLayout: gl.constexpr = _make_load_layout(
            BLOCK_DMODEL_POW2, STORE_VEC, num_warps, transposed=False
        )
        out = gl.convert_layout(out, layout=storeLayout)

        offs_rm = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, storeLayout))
        offs_om = start_m * BLOCK_M + offs_rm
        offs_od = gl.arange(0, BLOCK_DMODEL_POW2, layout=gl.SliceLayout(0, storeLayout))

        o_base = (
            o_ptr
            + off_z * stride_oz
            + off_q_head * stride_oh
            + cu_seqlens_q_start * stride_om
            + start_m * BLOCK_M * stride_om
        )
        o_offsets = (offs_rm[:, None] * stride_om + offs_od[None, :] * stride_on).to(
            gl.int32
        )

        overflow_size = end_m_idx - seqlen_q
        out_mask = gl.full([BLOCK_M, 1], True, dtype=gl.int1, layout=storeLayout)
        if overflow_size > 0:
            out_mask = out_mask & (offs_om[:, None] < seqlen_q)
        if PADDED_HEAD_OUT:
            out_mask = out_mask & (offs_od[None, :] < BLOCK_DMODEL_OUT)
        gl.amd.cdna4.buffer_store(out, ptr=o_base, offsets=o_offsets, mask=out_mask)


# ---------------------------------------------------------------------------
# 6. Host-side config
# ---------------------------------------------------------------------------


def _get_config(
    is_fp8: bool,
    has_pe: bool = False,
    causal: bool = False,
    v_head_dim: int = 0,
    sliding_window: int = -1,
    seqlen_k: int = 0,
    is_fp32: bool = False,
):
    """Tile / wave configuration for one masking + dtype mode.

    `BLOCK_M = 32 * num_warps`.  The wide tile (256 / 8 waves) is the default: two
    waves per SIMD overlap softmax with MFMA.  Causal attention below
    `causal_wide_min_seqlen_k` keys, and a causal sliding window, take the narrow
    tile (128 / 4 waves), which wastes less on the masked diagonal.
    """
    cfg_dir = resolve_config_dir("attention", "MHA", backend="gluon")
    fwd_cfg = load_config_json(f"{cfg_dir}/DEFAULT.json")["fwd"]
    if is_fp32:
        return fwd_cfg["fp32"]
    if is_fp8:
        # An exact 64-wide logical head can double BLOCK_N. Narrower logical
        # heads spill at that tile, even when their storage is padded to 64.
        if v_head_dim == 64 and "fp8_small_head" in fwd_cfg:
            return fwd_cfg["fp8_small_head"]
        if causal and v_head_dim > 64 and seqlen_k < fwd_cfg["fp8_lazy_min_seqlen_k"]:
            return fwd_cfg["fp8_short"]
        return fwd_cfg["fp8"]
    elif has_pe:
        # The wide tile fits only a V head <= 64 at BLOCK_N = 64; a wider one spills.
        if v_head_dim and v_head_dim <= 64 and "pe_narrow_v" in fwd_cfg:
            return fwd_cfg["pe_narrow_v"]
        if (
            "pe_wide" in fwd_cfg
            and sliding_window < 0
            and not (causal and seqlen_k < fwd_cfg["causal_wide_min_seqlen_k"])
        ):
            return fwd_cfg["pe_wide"]
        return fwd_cfg["pe"]
    elif v_head_dim > 128 and "wide_head" in fwd_cfg:
        # Past 128 the default tile spills.
        return fwd_cfg["wide_head"]
    elif causal and sliding_window >= 0 and "causal_window" in fwd_cfg:
        return fwd_cfg["causal_window"]
    elif (
        causal
        and "causal_short" in fwd_cfg
        and seqlen_k < fwd_cfg["causal_wide_min_seqlen_k"]
    ):
        if 64 < v_head_dim < 128:
            return fwd_cfg["causal_short_padded_head"]
        return fwd_cfg["causal_short"]
    elif causal and "causal" in fwd_cfg:
        if v_head_dim <= 64:
            return fwd_cfg["causal_small_head"]
        # A padded head spills under lazy rescale; it stays eager.
        if v_head_dim < 128 and "causal_padded_head" in fwd_cfg:
            return fwd_cfg["causal_padded_head"]
        return fwd_cfg["causal"]
    else:
        return fwd_cfg["default"]


def _get_m16_config(
    is_bf16: bool,
    causal: bool,
    varlen: bool,
    pe_head_dim: int,
    v_head_dim: int,
    sliding_window: int,
    seqlen_q: int,
    seqlen_k: int,
    batch: int,
    num_q_heads: int,
    num_cus: int,
):
    """The 16x16 config for a bf16 or fp16 call that does not return scores, or None where
    the 32x32 kernel is faster.

    Tile: the smallest one that gives each workgroup its own CU, or that holds all of Q.
    Small tiles fill the GPU on a small grid; on a full one, a larger tile loads K and V
    less often.  A causal grid counts half when its long and short workgroups share the
    CUs evenly: with one batch, which starts longest first, or with varlen, where short
    sequences leave workgroups empty.  With more full batches, two long ones can meet.

    Each mode has a minimum K length for each tile (null: never).  fp16 needs the row
    max, so it gains only from the small tile.  A head dim above 192 runs here at any K
    length: a 32x32 tile has at least 32 rows per wave, and their accumulators do not fit
    in the registers.
    """
    if not 16 < v_head_dim <= 256:
        return None
    # The bf16 rounding of P adds a little more error here: with a row max, the largest P
    # is exactly 1.  It averages out less over a few keys.
    if 0 <= sliding_window < 64:
        return None
    # A PE slice below 32 cannot be async-copied by 8 waves at BLOCK_N = 32.
    if pe_head_dim > 0 and (pe_head_dim < 32 or v_head_dim > 128):
        return None
    cfg_dir = resolve_config_dir("attention", "MHA", backend="gluon")
    m16_cfg = load_config_json(f"{cfg_dir}/DEFAULT.json")["fwd_m16"]

    if v_head_dim > 192:
        shape = "wide_head"
    elif v_head_dim > 128 or (pe_head_dim > 0 and v_head_dim > 64):
        shape = "wide"
    else:
        shape = "default"
    if shape == "wide_head":
        mode = "wide_head"
    elif not is_bf16:
        mode = "fp16"
    elif causal and sliding_window >= 0:
        mode = "causal_window"
    elif causal and varlen:
        mode = "causal_varlen"
    elif causal:
        mode = "causal"
    elif sliding_window >= 0:
        mode = "window"
    else:
        mode = "default"

    max_grid = num_cus * (2 if causal and (batch == 1 or varlen) else 1)
    tiles = m16_cfg["tiles"][shape]
    for tile, min_seqlen_k in zip(tiles, m16_cfg["min_seqlen_k"][mode]):
        block_m = tile["BLOCK_M"]
        grid = batch * num_q_heads * -(-seqlen_q // block_m)
        if seqlen_q <= block_m or grid <= max_grid:
            break
    if min_seqlen_k is None or seqlen_k < min_seqlen_k:
        return None
    return {**m16_cfg["common"], **tile}


# ---------------------------------------------------------------------------
# 7. The 16x16 MFMA kernel
# ---------------------------------------------------------------------------
#
# `_attn_fwd_m16` is a second entry, for bf16 and fp16.  At the power limit, 16x16 MFMAs
# use less power per cycle than 32x32 ones, so the clock is higher; and they allow a
# 64-row tile, which fills the GPU on a small grid.  The host picks the entry
# (`_get_m16_config`).
#
# Layouts, LDS staging, masks, scores and both K loops are shared with `_attn_fwd`.  What
# differs is the softmax.  A 16x16 MFMA spreads a row over 4 lanes instead of 2, so a row
# max or a row sum on the VALU costs more:
#
# Row sum: l = P @ ones, one more MFMA column.  l is `[BLOCK_M, 16]`, 16 equal columns.
#
# Zero origin (bf16): bf16 has the exponent range of fp32, so P = exp2(s) needs no row
# max.  `_zero_origin_ok` checks the result of a workgroup.  If a row fails, the
# workgroup repeats all its keys with a lazy row max, which doubles its time.  In log2
# units, a row fails if a score is above ~115, if all its scores are below ~-60, or if it
# has an inf or a NaN.  fp16 has too few exponent bits for this and always uses the lazy
# row max.


@gluon.jit
def _row_sum_m16(cfg, p_dot, l_i):
    """`l_i` plus the row sum of P, as P @ ones."""
    ones = gl.full([cfg.BLOCK_N, 16], 1.0, dtype=cfg.DTYPE, layout=cfg.dotV)
    return _mma(p_dot, ones, l_i, False)


@gluon.jit
def _exp2_m16(qk, m, qk_scale, SCALED: gl.constexpr):
    """exp2(score - m), with `qk` the scaled or unscaled score and `m` in log2 units.

    A lane holds two rows, so a packed subtract reads one m for both of its halves.  Keep
    m the first operand: as the second one, or in an fma, that can give a packed op with
    `op_sel:[0,1]`, which gfx950 does not support (random wrong rows) but LLVM emits.
    """
    if SCALED:
        x = -(m[:, None] - qk)
    else:
        x = ((m * (1.0 / qk_scale))[:, None] - qk) * -qk_scale
    return gl.exp2(x)


@gluon.jit
def _attn_softmax_pv_m16(cfg, acc, acc2, l_i, m_i, qk, v, v_hi):
    """Softmax and P@V of one tile of scaled scores, for the one-tile loop."""
    if cfg.ZERO_ORIGIN:
        p = gl.exp2(qk)
    else:
        m_new = gl.maximum(m_i, gl.max(qk, 1))
        p = _exp2_m16(qk, m_new, 1.0, True)
        alpha = gl.exp2(m_i - m_new)[:, None]
        m_i = m_new
        l_i = l_i * alpha
        acc = acc * alpha
        if cfg.D_HI_PV > 0:
            acc2 = acc2 * alpha
    p = gl.convert_layout(p.to(v.dtype), layout=cfg.dotP, assert_trivial=True)
    acc, acc2, l_i = _dot_pv(cfg, p, v, v_hi, acc, acc2, l_i)
    return acc, acc2, l_i, m_i


@gluon.jit
def _sc_vec1_m16(cfg, qk, m_run, qk_scale):
    """The pipeline's work on the scores of one tile in the dot2 cluster: half of the
    exp2, or the lazy row max.  Returns `(m_run, p, alpha)`; `p` goes to `_sc_vec2_m16`.
    """
    if cfg.ZERO_ORIGIN:
        q_lo, q_hi = _split_columns(qk)
        res = m_run, (gl.exp2(q_lo), q_hi), m_run
    else:
        # The max chain fills this cluster; all of exp2 waits for `_sc_vec2_m16`.
        tile_max = gl.reduce(qk, 1, _nan_max)
        if not cfg.SCALE_ON_Q:
            tile_max = tile_max * qk_scale
        m_new = _nan_max(m_run, tile_max)
        m_new = gl.where(m_new - m_run > cfg.LAZY_THRESHOLD, m_new, m_run)
        res = m_new, (qk, m_new), gl.exp2(m_run - m_new)
    return res


@gluon.jit
def _sc_vec2_m16(cfg, p, qk_scale):
    """The rest of that tile's exp2, in the next dot1 cluster, cast for P@V."""
    if cfg.ZERO_ORIGIN:
        p_lo, q_hi = p
        p = _join_columns(p_lo, gl.exp2(q_hi))
    else:
        qk, m = p
        p = _exp2_m16(qk, m, qk_scale, cfg.SCALE_ON_Q)
    return gl.convert_layout(p.to(cfg.DTYPE), cfg.dotP)


@gluon.jit
def _zero_origin_ok(cfg, acc, acc2, l_i, needed):
    """Whether every row in `needed` is in the range of the zero-origin pass: no P
    overflowed, and the row sum is at least 2^-60.  A P that underflows (below 2^-126) is
    then below 2^-66 of the row sum.  All waves get the same answer, because they must
    repeat the pass together."""
    FLT_MAX: gl.constexpr = 3.4028234663852886e38
    l_row = gl.max(l_i, axis=1)
    acc_max = gl.reduce(gl.abs(acc), 1, _nan_max)
    row_ok = (l_row >= 2.0**-60) & (l_row <= FLT_MAX) & (acc_max <= FLT_MAX)
    if cfg.D_HI_PV > 0:
        row_ok = row_ok & (gl.reduce(gl.abs(acc2), 1, _nan_max) <= FLT_MAX)
    return gl.sum(gl.where(needed & ~row_ok, 1, 0), axis=0) == 0


@gluon.jit
def _kv_pass_m16(
    cfg,
    kv,
    q,
    q_pe,
    qk_scale,
    m_init,
    k_base,
    v_base,
    blocks,
    start_m,
    seqlen_q,
    seqlen_k,
    window_min,
    IS_CAUSAL: gl.constexpr,
    SLIDING_WINDOW: gl.constexpr,
    ENABLE_SINK: gl.constexpr,
):
    """All keys of one M-block; `blocks` is what `_classify_k_blocks` returned.  Returns
    the unnormalized output `(acc, acc2)`, the row sum and the row max."""
    BLOCK_N: gl.constexpr = cfg.BLOCK_N
    (
        n_blocks,
        n_extra_tokens,
        skipped_blocks,
        window_blocks,
        masked_blocks,
        n_full_blocks,
    ) = blocks
    block_min = skipped_blocks * BLOCK_N
    block_max = n_blocks * BLOCK_N

    l_init = 1.0
    if cfg.ZERO_ORIGIN:
        # The sink's term enters l at its own value, and the origin stays 0.
        l_init = gl.exp2(m_init) if ENABLE_SINK else 0.0
        m_init = 0.0
    m_i = gl.full(
        [cfg.BLOCK_M], m_init, dtype=gl.float32, layout=gl.SliceLayout(1, cfg.mfma)
    )
    l_i = gl.full([cfg.BLOCK_M, 16], l_init, dtype=gl.float32, layout=cfg.mfma)
    acc = gl.zeros([cfg.BLOCK_M, cfg.D_LO], dtype=gl.float32, layout=cfg.mfma)
    if cfg.D_HI_PV > 0:
        acc2 = gl.zeros([cfg.BLOCK_M, cfg.D_HI_PV], dtype=gl.float32, layout=cfg.mfma)
    else:
        acc2 = acc  # never touched without a split P@V

    # Window-edge blocks.
    if SLIDING_WINDOW >= 0:
        k_base += skipped_blocks * BLOCK_N * kv.stride_kn
        v_base += skipped_blocks * BLOCK_N * kv.stride_vn
        if window_blocks > 0:
            km = KeyMask(
                _rows(cfg, start_m), seqlen_q, seqlen_k, n_extra_tokens, window_min
            )
            acc, acc2, l_i, m_i = _attn_fwd_inner(
                cfg,
                kv,
                None,
                km,
                acc,
                acc2,
                l_i,
                m_i,
                q,
                q_pe,
                k_base,
                v_base,
                block_min,
                block_min + window_blocks * BLOCK_N,
                qk_scale,
                WINDOW_MASK=True,
            )
            k_base += window_blocks * BLOCK_N * kv.stride_kn
            v_base += window_blocks * BLOCK_N * kv.stride_vn
            block_min = block_min + window_blocks * BLOCK_N

    # Full blocks, on the same terms as in `_attn_fwd`.
    pipelined = False
    if cfg.NUM_WARPS >= 8 or not cfg.HAS_PE:
        pipelined = n_full_blocks >= _MIN_PIPE_BLOCKS
        if pipelined:
            acc, acc2, l_i, m_i = _attn_fwd_pipelined(
                cfg,
                kv,
                acc,
                acc2,
                l_i,
                m_i,
                q,
                q_pe,
                k_base,
                v_base,
                n_full_blocks,
                qk_scale,
            )
            block_min = block_min + n_full_blocks * BLOCK_N
            block_max = n_blocks * BLOCK_N
            gl.barrier()  # WAR: the pipeline's last LDS reads vs. the next copies

    km = KeyMask(_rows(cfg, start_m), seqlen_q, seqlen_k, n_extra_tokens, window_min)
    if (not pipelined) and n_full_blocks > 0:
        block_max = block_min + n_full_blocks * BLOCK_N
        acc, acc2, l_i, m_i = _attn_fwd_inner(
            cfg,
            kv,
            None,
            km,
            acc,
            acc2,
            l_i,
            m_i,
            q,
            q_pe,
            k_base,
            v_base,
            block_min,
            block_max,
            qk_scale,
        )
        block_min = block_max
        block_max = n_blocks * BLOCK_N

    # Masked blocks: the causal diagonal and the ragged end of K.
    if masked_blocks > 0:
        k_base += n_full_blocks * BLOCK_N * kv.stride_kn
        v_base += n_full_blocks * BLOCK_N * kv.stride_vn
        acc, acc2, l_i, m_i = _attn_fwd_inner(
            cfg,
            kv,
            None,
            km,
            acc,
            acc2,
            l_i,
            m_i,
            q,
            q_pe,
            k_base,
            v_base,
            block_min,
            block_max,
            qk_scale,
            WINDOW_MASK=SLIDING_WINDOW >= 0,
            IS_CAUSAL=IS_CAUSAL,
            MASK_STEPS=True,
        )

    return acc, acc2, l_i, m_i


@gluon.jit
def _store_rows_m16(
    cfg,
    acc,
    acc2,
    lse,
    o_base,
    lse_base,
    start_m,
    seqlen_q,
    stride_om,
    stride_on,
    stride_lse_m,
    BLOCK_DMODEL_OUT: gl.constexpr,
):
    """Store the output and the LSE (when `lse_base` is not None) of one M-block."""
    BLOCK_M: gl.constexpr = cfg.BLOCK_M
    if lse_base is not None:
        offs_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, cfg.mfma))
        gl.amd.cdna4.buffer_store(
            lse,
            ptr=lse_base,
            offsets=(offs_m * stride_lse_m).to(gl.int32),
            mask=_rows(cfg, start_m) < seqlen_q,
        )
    _store_out(
        acc,
        o_base,
        start_m * BLOCK_M,
        seqlen_q,
        stride_om,
        stride_on,
        0,
        cfg.D_LO,
        BLOCK_DMODEL_OUT,
        BLOCK_M,
        8,
        cfg.NUM_WARPS,
    )
    if cfg.D_HI_PV > 0:
        _store_out(
            acc2,
            o_base,
            start_m * BLOCK_M,
            seqlen_q,
            stride_om,
            stride_on,
            cfg.D_LO,
            cfg.D_HI_PV,
            BLOCK_DMODEL_OUT,
            BLOCK_M,
            8,
            cfg.NUM_WARPS,
        )


_attn_fwd_m16_repr = make_kernel_repr(
    "_attn_fwd_m16_gluon",
    [
        "IS_CAUSAL",
        "NUM_Q_HEADS",
        "NUM_K_HEADS",
        "BLOCK_M",
        "BLOCK_N",
        "BLOCK_DMODEL",
        "HEAD_STRIDE_ALIGN",
        "VARLEN",
        "NUM_XCD",
        "USE_INT64_STRIDES",
        "ENABLE_SINK",
        "SLIDING_WINDOW",
        "LAZY_RESCALE_THRESHOLD",
    ],
)


@gluon.jit(repr=_attn_fwd_m16_repr)
def _attn_fwd_m16(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    softmax_lse_ptr,
    s_dmask_ptr,
    descale_q_ptr,
    descale_k_ptr,
    descale_v_ptr,
    sink_ptr,
    sm_scale,
    cu_seqlens_q,
    cu_seqlens_k,
    SEQLEN_Q,
    SEQLEN_K,
    stride_qz_in,
    stride_qh_in,
    stride_qm_in,
    stride_qk_in,
    stride_kz_in,
    stride_kh_in,
    stride_kn_in,
    stride_kk_in,
    stride_vz_in,
    stride_vh_in,
    stride_vn_in,
    stride_vk_in,
    stride_oz_in,
    stride_oh_in,
    stride_om_in,
    stride_on_in,
    stride_lse_z_in,
    stride_lse_h_in,
    stride_lse_m_in,
    stride_sd_z_in,
    stride_sd_h_in,
    stride_sd_m_in,
    stride_sd_n_in,
    stride_descale_q_z_in,
    stride_descale_k_z_in,
    stride_descale_v_z_in,
    NUM_Q_HEADS: gl.constexpr,
    NUM_K_HEADS: gl.constexpr,
    IS_CAUSAL: gl.constexpr,
    VARLEN: gl.constexpr,
    BATCH,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_DMODEL: gl.constexpr,
    BLOCK_DMODEL_POW2: gl.constexpr,
    BLOCK_DMODEL_PE: gl.constexpr,
    BLOCK_DMODEL_OUT: gl.constexpr,
    NUM_XCD: gl.constexpr,
    USE_INT64_STRIDES: gl.constexpr,
    IS_FP8: gl.constexpr,
    FP8_MAX: gl.constexpr,
    ENABLE_SINK: gl.constexpr,
    SLIDING_WINDOW: gl.constexpr,
    RETURN_SCORES: gl.constexpr,
    HEAD_STRIDE_ALIGN: gl.constexpr,
    KV_STRIDE_ALIGN: gl.constexpr,
    SCALE_ON_Q: gl.constexpr,
    LAZY_RESCALE_THRESHOLD: gl.constexpr,
    num_warps: gl.constexpr,
):
    """The arguments are those of `_attn_fwd`, so the host launches either kernel the same
    way.  The fp8 and scores ones are unused."""
    DTYPE: gl.constexpr = k_ptr.dtype.element_ty
    ZERO_ORIGIN: gl.constexpr = DTYPE == gl.bfloat16
    gl.static_assert(DTYPE == gl.bfloat16 or DTYPE == gl.float16, "bf16 or fp16 only")
    gl.static_assert(not RETURN_SCORES, "the 32x32 kernel returns scores")
    gl.static_assert(LAZY_RESCALE_THRESHOLD > 0, "the row max is always lazy")
    gl.static_assert(
        kv_async_copy_ok(
            BLOCK_DMODEL_POW2,
            BLOCK_DMODEL_PE,
            BLOCK_N,
            num_warps,
            DTYPE.primitive_bitwidth,
            KV_STRIDE_ALIGN,
        ),
        "K/V cannot be async-copied for this tile; the host must make K/V contiguous",
    )
    cfg = MhaConfig(
        BLOCK_M,
        BLOCK_N,
        BLOCK_DMODEL,
        BLOCK_DMODEL_POW2,
        BLOCK_DMODEL_PE,
        False,
        SCALE_ON_Q,
        False,
        0.0 if ZERO_ORIGIN else LAZY_RESCALE_THRESHOLD,
        DTYPE,
        KV_STRIDE_ALIGN,
        num_warps,
        MFMA_M=16,
        ZERO_ORIGIN=ZERO_ORIGIN,
    )
    RCP_LN2: gl.constexpr = 1.4426950408889634
    LN2: gl.constexpr = 0.6931471824645996

    INT64: gl.constexpr = USE_INT64_STRIDES
    stride_qz = _stride(stride_qz_in, INT64)
    stride_qh = _stride(stride_qh_in, INT64)
    stride_qm = _stride(stride_qm_in, INT64)
    stride_qk = _stride(stride_qk_in, INT64)
    stride_kz = _stride(stride_kz_in, INT64)
    stride_kh = _stride(stride_kh_in, INT64)
    stride_kn = _stride(stride_kn_in, INT64)
    stride_kk = _stride(stride_kk_in, INT64)
    stride_vz = _stride(stride_vz_in, INT64)
    stride_vh = _stride(stride_vh_in, INT64)
    stride_vn = _stride(stride_vn_in, INT64)
    stride_vk = _stride(stride_vk_in, INT64)
    stride_oz = _stride(stride_oz_in, INT64)
    stride_oh = _stride(stride_oh_in, INT64)
    stride_om = _stride(stride_om_in, INT64)
    stride_on = _stride(stride_on_in, INT64)
    stride_lse_z = _stride(stride_lse_z_in, INT64)
    stride_lse_h = _stride(stride_lse_h_in, INT64)
    stride_lse_m = _stride(stride_lse_m_in, INT64)

    # The alignment the host measured: see `_attn_fwd`.
    if KV_STRIDE_ALIGN > 1:
        stride_kz = gl.multiple_of(stride_kz, KV_STRIDE_ALIGN)
        stride_kh = gl.multiple_of(stride_kh, KV_STRIDE_ALIGN)
        stride_kn = gl.multiple_of(stride_kn, KV_STRIDE_ALIGN)
        stride_vz = gl.multiple_of(stride_vz, KV_STRIDE_ALIGN)
        stride_vh = gl.multiple_of(stride_vh, KV_STRIDE_ALIGN)
        stride_vn = gl.multiple_of(stride_vn, KV_STRIDE_ALIGN)

    off_z, off_q_head, start_m = _remap_xcd(
        gl.cdiv(SEQLEN_Q, BLOCK_M), BATCH, NUM_Q_HEADS, NUM_XCD, IS_CAUSAL
    )
    if VARLEN:
        q_start = gl.load(cu_seqlens_q + off_z)
        seqlen_q = gl.load(cu_seqlens_q + off_z + 1) - q_start
        if start_m * BLOCK_M >= seqlen_q:
            return
        k_start = gl.load(cu_seqlens_k + off_z)
        seqlen_k = gl.load(cu_seqlens_k + off_z + 1) - k_start
    else:
        q_start = 0
        k_start = 0
        seqlen_q = SEQLEN_Q
        seqlen_k = SEQLEN_K

    grp_sz: gl.constexpr = NUM_Q_HEADS // NUM_K_HEADS
    off_k_head = off_q_head // grp_sz
    qh_off = off_q_head * stride_qh
    kh_off = off_k_head * stride_kh
    vh_off = off_k_head * stride_vh
    if HEAD_STRIDE_ALIGN > 1:
        qh_off = gl.multiple_of(qh_off, HEAD_STRIDE_ALIGN)
        kh_off = gl.multiple_of(kh_off, HEAD_STRIDE_ALIGN)
        vh_off = gl.multiple_of(vh_off, HEAD_STRIDE_ALIGN)

    qk_scale = sm_scale * RCP_LN2
    q, q_pe = _load_q(
        cfg,
        q_ptr,
        off_z,
        qh_off,
        q_start,
        start_m,
        seqlen_q,
        stride_qz,
        stride_qm,
        stride_qk,
        qk_scale,
        NUM_Q_HEADS,
    )
    k_base = k_ptr + off_z * stride_kz + kh_off + k_start * stride_kn
    v_base = v_ptr + off_z * stride_vz + vh_off + k_start * stride_vn
    kv = KVStage.initialize(
        cfg, k_ptr, v_ptr, stride_kk, stride_kn, stride_vk, stride_vn
    )
    o_base = (
        o_ptr
        + off_z * stride_oz
        + off_q_head * stride_oh
        + q_start * stride_om
        + start_m * BLOCK_M * stride_om
    )
    if softmax_lse_ptr is not None:
        lse_base = (
            softmax_lse_ptr
            + off_z * stride_lse_z
            + off_q_head * stride_lse_h
            + q_start * stride_lse_m
            + start_m * BLOCK_M * stride_lse_m
        )
    else:
        lse_base = None

    # The initial row max, as in `_attn_fwd`: the sink, or a finite one with a window,
    # which can mask whole rows of a block.
    if ENABLE_SINK:
        m_init = gl.fma(gl.load(sink_ptr + off_q_head).to(gl.float32), RCP_LN2, 0.0)
    elif SLIDING_WINDOW >= 0:
        m_init = -1.0e30
    else:
        m_init = float("-inf")
    # Lowest key each row may attend; like the causal mask, bottom-right aligned.
    if SLIDING_WINDOW >= 0:
        window_min = _rows(cfg, start_m) + (seqlen_k - seqlen_q - SLIDING_WINDOW)
    else:
        window_min = None

    blocks = _classify_k_blocks(
        start_m, seqlen_q, seqlen_k, BLOCK_M, BLOCK_N, IS_CAUSAL, SLIDING_WINDOW
    )
    if IS_CAUSAL:
        no_key = blocks[0] <= 0
        if no_key:
            # A causal M-block that sees no key: zero output, zero LSE.  Built in
            # _store_out's layout: a conversion takes LDS, and with it a CU has room for
            # only one workgroup.
            acc = gl.zeros(
                [BLOCK_M, cfg.D_LO],
                dtype=gl.float32,
                layout=_make_load_layout(cfg.D_LO, 8, num_warps, False),
            )
            if cfg.D_HI_PV > 0:
                acc2 = gl.zeros(
                    [BLOCK_M, cfg.D_HI_PV],
                    dtype=gl.float32,
                    layout=_make_load_layout(cfg.D_HI_PV, 8, num_warps, False),
                )
            else:
                acc2 = acc
            lse = gl.zeros(
                [BLOCK_M], dtype=gl.float32, layout=gl.SliceLayout(1, cfg.mfma)
            )
            _store_rows_m16(
                cfg,
                acc,
                acc2,
                lse,
                o_base,
                lse_base,
                start_m,
                seqlen_q,
                stride_om,
                stride_on,
                stride_lse_m,
                BLOCK_DMODEL_OUT,
            )
            return

    acc, acc2, l_i, m_i = _kv_pass_m16(
        cfg,
        kv,
        q,
        q_pe,
        qk_scale,
        m_init,
        k_base,
        v_base,
        blocks,
        start_m,
        seqlen_q,
        seqlen_k,
        window_min,
        IS_CAUSAL,
        SLIDING_WINDOW,
        ENABLE_SINK,
    )
    if ZERO_ORIGIN:
        # Rows past the end of Q, and rows before the causal start, may see no key.
        rows = _rows(cfg, start_m)
        needed = rows < seqlen_q
        if IS_CAUSAL:
            needed = needed & (rows >= seqlen_q - seqlen_k)
        if not _zero_origin_ok(cfg, acc, acc2, l_i, needed):
            gl.barrier()  # WAR: the first pass's last LDS reads vs. the next copies
            online_cfg = MhaConfig(
                BLOCK_M,
                BLOCK_N,
                BLOCK_DMODEL,
                BLOCK_DMODEL_POW2,
                BLOCK_DMODEL_PE,
                False,
                SCALE_ON_Q,
                False,
                LAZY_RESCALE_THRESHOLD,
                DTYPE,
                KV_STRIDE_ALIGN,
                num_warps,
                MFMA_M=16,
            )
            acc, acc2, l_i, m_i = _kv_pass_m16(
                online_cfg,
                kv,
                q,
                q_pe,
                qk_scale,
                m_init,
                k_base,
                v_base,
                blocks,
                start_m,
                seqlen_q,
                seqlen_k,
                window_min,
                IS_CAUSAL,
                SLIDING_WINDOW,
                ENABLE_SINK,
            )

    l_row = gl.max(l_i, axis=1)  # 16 equal columns
    l_recip = (1.0 / l_row)[:, None]
    acc = acc * l_recip
    if cfg.D_HI_PV > 0:
        acc2 = acc2 * l_recip
    lse = (m_i + gl.log2(l_row)) * LN2
    if IS_CAUSAL:
        # Rows before the causal start saw only -inf scores and hold NaN; zero them.
        row_ok = _rows(cfg, start_m) >= seqlen_q - seqlen_k
        acc = gl.where(row_ok[:, None], acc, 0.0)
        if cfg.D_HI_PV > 0:
            acc2 = gl.where(row_ok[:, None], acc2, 0.0)
        lse = gl.where(row_ok, lse, 0.0)
    _store_rows_m16(
        cfg,
        acc,
        acc2,
        lse,
        o_base,
        lse_base,
        start_m,
        seqlen_q,
        stride_om,
        stride_on,
        stride_lse_m,
        BLOCK_DMODEL_OUT,
    )
