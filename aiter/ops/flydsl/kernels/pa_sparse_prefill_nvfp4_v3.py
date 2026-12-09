# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors

"""gfx1250 NVFP4 sparse-prefill attention with the tile's rows split over waves.

``pa_sparse_prefill_nvfp4_v2`` splits a page's 128 tokens over the CTA's four
waves, so every wave keeps every row's softmax state and O; the tile stops at
two rows. Here a CTA takes ``tile_rows`` (8) consecutive rows of one KV head and
wave w owns ``tile_rows // 4`` of them (two at 8: v2 tq2's state a wave),
walking every token of the pages its rows selected. A row of the
synthetic M3.1 picks then walks 3.0-3.5 union pages instead of v2's 8.8-9.4.

The union of the tile's page tables is built as in v1/v2, each key's first
entry looked up in two hashed LDS tables (v2's scan where both miss). Each
union page then goes to one of two phases, by how many waves select it:

* phase A, ``share_min`` or more waves: a CTA ring of whole pages. Wave w DMAs
  plane w of the page (K, V, K scales, V scales: one tensor DMA a page and wave),
  and a CTA barrier a page publishes the planes and frees the oldest slot. Wave
  w then dequantizes the page's V quarter w once for the CTA (the 32x16x128
  selector WMMA, to FP16 in the PV A operand's order) into a shared V buffer,
  and a second barrier publishes it. Every wave passes every A page's barriers;
  it computes only the 32-token quarters its rows reach, its PV operands read
  from the shared V (V_AHEAD blocks in flight).
* phase B, the rest: each wave alone, over the 32-token quarters of its own
  pages, through a wave-private ring of quarter slots (no barrier, V
  dequantized by the wave). A quarter's K/V pair of planes (the codes, then
  the scales) stages with one 2-D tensor DMA, its row stride the distance
  between the two pointers (``tdm_fold``), or two. With room, the B rings take
  A ring frames the A walk has freed.

A row's phase-B pages run on the wave that holds its softmax state, and a CTA
lasts until its slowest wave's B walk ends. At tile_rows 8 the rows are paired
in the prologue (largest-first): by each row's pages too few rows select for
phase A, the fewest with the most, so the waves' B walks are even.

Each wave walks a list of (page, quarter) items from LDS, A's in one loop and
B's in a second; the page step on a quarter is v2's (rows paired when both
selected the page, the query terms in VGPRs). The walk reads its metadata a
step ahead (the next item's word, the ring entry an A page stages, the page's
V planes before its barrier), so no LDS latency sits between a step's start
and its first DMA or WMMA. An A page's K planes are published a page early
too, so a page head step reads its K tiles before the page's barriers, not
after them. The K/V codes sit in LDS with 16 B of padding every 4 token rows,
so the operand reads hit all 64 banks. A row has one owner, so the epilogue
scales and stores without a cross-wave merge.

Numerics: QK is v2's (FP32 over the exact NVFP4 K and the query's two FP8
terms); a row's pages accumulate in A-then-B order. Each lane sums P over its
16 tokens of a head, and the head's two lanes add their sums once, at the end,
instead of every quarter as v2 does. PV takes FP16 operands where v2 takes
BF16: NVFP4 V is exact in both, P rounds 8x finer. That margin
pays for a lazy softmax reference: a row's moves only when a head's maximum
passes it by ``2**REBASE_LOG2``, so the accumulator rescale (64 FP32 products a
row) runs on a few of a row's quarters instead of about half of them. A paired
A step computes P from the reference before that test and recomputes it in the
rare branch that moves the reference (see run_rows), bit for bit. P is
computed ``2**P_SHIFT`` above the reference: at most ``2**P_MAX_LOG2``, and
FP16-normal down to ``2**-(14 + P_SHIFT)`` of a head's running maximum. The
error vs FP32 is below v2's.

``quant_mx``: o_proj's MXFP8 input instead of the BF16 rows, as v2 writes it
(``op_mxfp8``): a wave holds each of its rows' 16 heads x 128 dims, so a
32-dim group lies on a lane and its ``lane ^ 16`` partner and needs no LDS;
rows past ``rows`` up to ``quant_rows`` (a padded token bucket) get FP8 zeros
and unit scales, row ``r`` of KV head ``h`` at ``r * kv_heads + h`` as the
real rows. Small grids (under about 1536 v3 CTAs on MI455X) run faster
on v2 at ``tile_rows`` 2; the caller routes them.

``dbg`` (benchmark decomposition only): 1 the walk and its DMA without math,
2 prologue and epilogue only, 3 the math without DMA (barriers kept).
"""

import math
import numbers

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.rocdl import tdm_ops
from flydsl.expr.rocdl.experimental import sched_vgpr
from flydsl.expr.typing import ReductionOp, T

from .pa_decode.op_lds import Gfx1250Memory, _gptr
from .pa_decode.op_mxfp8 import E8M0_ONE, MxFp8Groups
from .pa_decode.pipeline_nvfp4 import (
    _E4M3_ONE,
    _ROW,
    _SROW,
    _TOKENS,
    _attr,
    _e8m0_pow2,
    _f32_bits,
    _pow2,
    _wmma_scale16,
)
from .pa_decode.traits import LOG2E
from .utils import rcp_f32

# The geometry and the page-step helpers of #8459's pa_sparse_prefill_nvfp4 (v1)
# and pa_sparse_prefill_nvfp4_v2, the same code, kept here so that this module
# stands alone.
WAVE = 32
NWARP = 4
THREADS = WAVE * NWARP
GROUP = 16
HEAD_DIM = 128
PAGE = 128
TOPK = 16
QUERY_TERMS = 2


class _Lds(Gfx1250Memory):
    """``Gfx1250Memory``'s LDS accessors and tensor DMA over a raw LDS base
    (BF16-element DMA addressing, as the decode wave tile uses)."""

    class _T:
        kv_dtype = fx.BFloat16

    def __init__(self, base):
        self.base = base
        self.t = self._T


def _bound_stride(tq):
    """Bytes of one union page's (row) bound row: whole dwords."""
    return (tq + 3) // 4 * 4


def _wmma_scale16_32x16(a, b, scale_a, scale_b):
    """32x16x128 e2m1 x e2m1 WMMA, E4M3 scales per 16 (raw ROCDL: no FlyDSL atom
    takes E4M3 block scales)."""
    return fx.Vector(
        fx.rocdl.wmma_scale16_f32_32x16x128_f4(
            fx.Vector.make_type(16, fx.Float32),
            fx.as_ir_value(a),
            fx.as_ir_value(b),
            fx.as_ir_value(fx.Vector.filled(16, 0.0, fx.Float32)),
            fx.as_ir_value(scale_a),
            fx.as_ir_value(scale_b),
            modC=_attr("#rocdl<wmma_c_modifier none>"),
            scaleAType=_attr("#rocdl<wmma_matrix_scale row0>"),
            fmtScaleA=_attr("#rocdl<wmma_matrix_scale_format e4m3>"),
            scaleBType=_attr("#rocdl<wmma_matrix_scale row0>"),
            fmtScaleB=_attr("#rocdl<wmma_matrix_scale_format e4m3>"),
            reuseA=False,
            reuseB=False,
        ).result
    )


def _query_scales(half, scale_words):
    result = []
    lower = half == 0
    for mine in scale_words:
        other = fx.Int32(mine.shuffle_xor(16, WAVE))
        even = lower.select(mine, other)
        odd = lower.select(other, mine)
        lo = (
            (even & 0xFF)
            | ((odd & 0xFF) << 8)
            | ((even & 0xFF00) << 8)
            | ((odd & 0xFF00) << 16)
        )
        hi = (
            ((even >> 16) & 0xFF)
            | (((odd >> 16) & 0xFF) << 8)
            | (((even >> 24) & 0xFF) << 16)
            | (((odd >> 24) & 0xFF) << 24)
        )
        result.append(
            fx.Vector.from_elements([lo, hi], dtype=fx.Int32).bitcast(fx.Int64)[0]
        )
    return result


def _selector_operand(lane16):
    one = fx.Int32(2) << ((lane16 % 8) * 4)
    even = (lane16 < 8).select(one, fx.Int32(0))
    odd = (lane16 >= 8).select(one, fx.Int32(0))
    return fx.Vector.from_elements([even, odd] * 4, dtype=fx.Int32)


def _bound_mask(bound, warp, half):
    out = []
    for i in range_constexpr(16):
        n, r = i // 8, i % 8
        token = warp * _TOKENS + n * 16 + half * 8 + r
        out.append((token < bound).select(fx.Float32(0.0), fx.Float32(float("-inf"))))
    return fx.Vector.from_elements(out, dtype=fx.Float32)


def _qk_tile(q, k_tile):
    """One 16-token tile's raw scores (8 a lane: tokens 8 half + r)."""
    k_rows, k_scale = k_tile
    s = fx.Vector.filled(8, 0.0, fx.Float32)
    for operand, qscale in q:
        s = _wmma_scale16(
            k_rows, operand, s, k_scale, qscale, "fp4_e2m1", "fp8_e4m3", "e8"
        )
    return s


def _qk(q, k_tiles):
    """Raw scores (16 a lane: tokens 8 half + r of both 16-token tiles)."""
    raw = []
    for n in range_constexpr(2):
        s = _qk_tile(q, k_tiles[n])
        raw.extend([s[r] for r in range_constexpr(8)])
    return fx.Vector.from_elements(raw, dtype=fx.Float32)


def _rescale(acc, corr):
    scaled = fx.Vector.from_elements(
        [acc[b][e] for b in range_constexpr(8) for e in range_constexpr(8)],
        dtype=fx.Float32,
    ) * fx.Vector.from_elements([corr], dtype=fx.Float32).broadcast_to(64)
    return [
        fx.Vector.from_elements(
            [scaled[b * 8 + e] for e in range_constexpr(8)], dtype=fx.Float32
        )
        for b in range_constexpr(8)
    ]


def _probs(raw, ref, unit, dtype=fx.BFloat16, exchange=True):
    """(P operand in ``dtype``, its lane sum over both halves) relative to ``ref``.
    ``exchange=False``: the sum over this lane's tokens only (the caller adds
    the ``lane ^ 16`` half's)."""
    safe = (ref > fx.Float32(float("-inf"))).select(ref, fx.Float32(0.0))
    p = fx.Vector(
        fx.exp2(
            fx.math.fma(
                raw,
                fx.Vector.filled(16, unit, fx.Float32),
                fx.Vector.from_elements([-safe], dtype=fx.Float32).broadcast_to(16),
            ),
            fastmath="afn",
        )
    )
    part = p
    width = 16
    while width > 2:
        width //= 2
        part = fx.Vector.from_elements(
            [part[i] for i in range_constexpr(width)], dtype=fx.Float32
        ) + fx.Vector.from_elements(
            [part[width + i] for i in range_constexpr(width)], dtype=fx.Float32
        )
    total = part[0] + part[1]
    if const_expr(exchange):
        total = total + total.shuffle_xor(16, WAVE)
    return p.to(dtype), total


TILE_ROWS = (4, 8)
QUARTERS = PAGE // _TOKENS
# K/V code planes in LDS: in 64-B token rows, tokens t and t + 4 start on the
# same 16 of the 64 four-byte LDS banks, so an operand read (16 tokens x two
# 16-B halves a ds_load_b128) touches 32 banks and takes 4 LDS clocks instead
# of 2. The tensor DMA pads _PAD_BYTES after every _PAD_ROWS token rows (TDM pad
# interval 64 dwords, amount 4) and the reads add (token // 4) * 16, so they
# touch every bank twice (x1.024 on the M3.1 chunks, paired A/B; padding the A
# ring alone keeps a second lane offset live and spills). The scale planes'
# 8-B reads stay packed. A code plane of 32 token rows: _QPLANE bytes.
_PAD_ROWS = 4
_PAD_BYTES = 16
_PAD_TILE = 16 // _PAD_ROWS * _PAD_BYTES
_QPLANE = _TOKENS * _ROW + _TOKENS // _PAD_ROWS * _PAD_BYTES
# A B ring quarter slot: v2's slot layout (a quarter's K, V, K scales and V
# scales back to back, so a K/V pair is one 2-D tensor DMA) with padded codes.
B_PLANE_KS = 2 * _QPLANE
B_PLANE_VS = B_PLANE_KS + _TOKENS * _SROW
B_SLOT = B_PLANE_VS + _TOKENS * _SROW
# An A ring frame: one page's planes, each over all 128 tokens (an A ring slot),
# or four B quarter slots.
A_PLANE_V = QUARTERS * _QPLANE
A_PLANE_KS = 2 * A_PLANE_V
A_PLANE_VS = A_PLANE_KS + PAGE * _SROW
A_SLOT = A_PLANE_VS + PAGE * _SROW
# Fields of the A ring's tensor DMA descriptors (see ``stage_a``; CDNA5 ISA
# guide, section 10.11.4, Tables 62-63): group 0 word 0 count 1 (a valid
# tensor), word 3 type 2 (bits 127:126).
_TDM_VALID = 1
_TDM_IMAGE = -(1 << 31)


def _vgpr_at(value, reg):
    """``value`` placed at VGPRs ``reg``.. by a soft register allocation hint.
    ``sched_vgpr`` is FlyDSL's experimental register placement hint (a pre-RA
    hint from its LLVM patch, not upstream LLVM; no stable FlyDSL API places a
    value in given registers), kept in this one helper (see _dq_dest and
    _dq_stage)."""
    return fx.Vector(sched_vgpr(value, reg, soft=True))


def _dq_dest(w, b):
    """The selector WMMA result ``w`` of V dims block ``b`` (16 VGPRs) placed
    at VGPR _DQ_DEST[b % 2], so consecutive blocks alternate between two
    destinations.
    The V dequant runs 8 selector WMMAs a quarter, each followed by its 8
    FP16 converts (then its LDS stores or PV WMMAs). The register allocator
    gives every block the same destination, so WMMA b + 1 overwrites the
    registers block b's converts still read: the compiler pads each with
    v_nops (the hardware does not check co-executing WMMA / VALU operands,
    CDNA5 ISA guide, sections 5.7.2 and 7.12.1) and the chain runs serially.
    With two destinations WMMA b + 1 issues right after WMMA b, and block b's
    converts co-execute under it. Register placement only: bit-exact (x1.011
    on the M3.1 chunks, paired A/B). The soft hint gives the same ISA as a
    strict one here. Used in share_v and in phase B's single-row bodies only:
    pinning the paired B body (phase B's register peak) spills and
    re-schedules the A walk, and at tile_rows 4 the pins re-allocate the whole
    kernel."""
    return _vgpr_at(w, _DQ_DEST[b % 2])


def _dq_stage(v, b, pinned=1):
    """The FP16 PV operand ``v`` of V dims block ``b`` in phase B's private
    bodies, placed at VGPR _DQ_STAGE when ``b % 2 == pinned``: two staging
    buffers, _DQ_STAGE for every second block and the register allocator's
    for the others. The single-row bodies pin the odd blocks (below), the
    paired body the even ones (see v_tile).
    With one buffer, block b + 1's converts overwrite the registers block b's
    PV WMMA still reads, and the compiler pads each block with v_nops (as in
    _dq_dest); with two, block b + 1's converts co-execute under block b's PV
    WMMA. At _DQ_STAGE it keeps the A walk's schedule and does not spill:
    the allocator moves the B item's K tiles from there into VGPRs 256-271
    and renames a few A-walk registers within their 256-VGPR segment.
    Pinning the even blocks too (to the allocator's 40, or 256) re-schedules
    the A walk or spills; odd blocks at 256 instead add 56 VGPR-MSB switches
    (x1.013-1.017 instead of x1.018-1.019 on the quick cases). Register
    placement only: bit-exact (x1.006-1.010 on the M3.1 chunks, x1.024-1.046
    on less correlated picks, paired A/B)."""
    if b % 2 == pinned:
        return _vgpr_at(v, _DQ_STAGE)
    return v


def _tdm_config(padded):
    """Group 1 word 0 of a BF16-element plane DMA: data_size 2 B and, for a
    code plane (``padded``), the LDS padding (_PAD_BYTES every _PAD_ROWS token
    rows); no multicast, atomic barrier or iteration."""
    word = 1 << 16
    if padded:
        interval, amount = tdm_ops.compute_padding_encoding(
            _PAD_ROWS * _ROW // 2, _PAD_BYTES // 2, 16
        )
        word |= (1 << 20) | (interval << 22) | (amount << 25)
    return word


# The shared V of an A page: FP16 in the PV A operand's VGPR order, quarter q
# (32 tokens, dequantized by wave q), dims block b, lane half j at
# q * V_QUARTER + b * 1024 + j * 512, 16 B a lane.
V_QUARTER = _TOKENS * HEAD_DIM * 2
# A query row (16 heads x 128 BF16) passing through the shared V buffer in
# the prologue (see load_q), lane-major: slice s (dims 16 s .. 16 s + 15 of the
# lane's head and half) at s * Q_SLICE + lane * 16.
Q_SLICE = WAVE * 16
Q_ROW_BYTES = 8 * Q_SLICE
# Shared V blocks a wave keeps in flight: 5 issued before QK, then each 5 ahead of
# its PV (4: 0.958x, 6 and 8 spill in the loop; paired A/B on the M3.1 chunks).
# A paired step reads the rest after row 1's block PV_READ_AFTER (``pv_pair``).
V_AHEAD = 5
PV_READ_AFTER = 2
# VGPR bases of the V dequant's selector WMMA results at tile_rows 8: dims
# block b's goes to _DQ_DEST[b % 2] (see ``_dq_dest``).
_DQ_DEST = (80, 96)
# VGPR base of the odd V dims blocks' FP16 PV operand in phase B's single-row
# bodies at tile_rows 8 (see ``_dq_stage``).
_DQ_STAGE = 248
# share_v's LDS store groups at tile_rows 8: V dims blocks a group, in order
# (see share_v).
_SHARE_GROUPS = (3, 2, 3)
# Item word: bounds of the wave's rows (8 bits each), the token quarter, A's page
# head flag, the LDS frame and quarter slot it is read from, the A page's index
# in the A list and (A items) "this wave dequantizes its quarter of the V".
_Q_SHIFT, _HEAD_SHIFT, _SLOT_SHIFT, _FRAME_SHIFT, _IDX_SHIFT = 16, 18, 19, 21, 24
_DQ_SHIFT = 31
# FP16 P (see the module notes): at most 2**P_MAX_LOG2, computed P_SHIFT above
# the reference, which moves when a head's maximum passes it by 2**REBASE_LOG2
# (0: 0.959x, 4: 0.989x, 12: 1.000x of 8's speed; paired A/B on the M3.1 chunks).
P_MAX_LOG2 = 15
REBASE_LOG2 = 8
P_SHIFT = P_MAX_LOG2 - REBASE_LOG2
# User wave priority (s_setprio) of the prologue, the A walk and the B walk
# (with the epilogue). A wave's issue priority is its user priority, then its
# age (CDNA5 ISA, S_SETPRIO), so at equal user priority a younger CTA's A walk,
# whose waves meet at every A page's barriers, yields issue slots to an older
# CTA's barrier-free B walk on the same SIMD while its other waves wait at the
# next barrier. The A walk runs above both (x1.012 on the M3.1 chunks; B or the
# prologue above A gains nothing).
PRIO_PROLOGUE, PRIO_A, PRIO_B = 1, 2, 0
# A union key's first entry: each valid entry's index goes into slot h(key) of
# two hashed tables of 2**HASH_LOG2 indices (atomic min), so a slot holds the
# lowest entry of the keys hashing there. The tables sit in the A ring's first
# frames, which no DMA writes before the third union barrier.
HASH_LOG2 = 11
HASH_SLOTS = 1 << HASH_LOG2
# Multiplicative hash constants (2**32 / golden ratio and murmur3's second mix
# constant), as signed 32-bit values; a key's slot is its product's top bits.
_HASH_MUL = (-1640531535, -2048144777)
# The prologue prefetches the table and context rows of the tile this many
# tiles ahead (x1.003 on the M3.1 chunks with the rest of the prologue as here;
# 8: -0.1%, 96 / 256: -0.05 to -0.1%), into the SE-scope cache (scope 8; device
# scope -0.06%).
PREFETCH_TILES = 32
_PREFETCH_SCOPE = 8
# At tile_rows 8 it also prefetches the query rows of the tile
# PREFETCH_TILES ahead, as non-speculative L2 prefetches to SE scope (cache
# policy 9: SCOPE SE, TH 1 = RT non-speculative for an L2 prefetch, CDNA5 ISA
# guide 4.1.1): the addresses are valid rows of the query. x1.001 on the M3.1
# chunks, x1.004 on the quick cases (paired A/B, both orders); 64 tiles ahead
# the same within noise.
_QUERY_PREFETCH_POLICY = 9

# Sorting network for the 8 rows' keys (Batcher's odd-even merge, 19
# compare-exchanges, uniform values: SALU min/max).
_SORT8 = (
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7),
    (1, 2),
    (5, 6),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
    (2, 4),
    (3, 5),
    (1, 2),
    (3, 4),
    (5, 6),
)

_CACHE = {}


def _b_alias(nb_a, nb_b):
    """The B rings fit the A frames the last A page leaves free."""
    return nb_b < nb_a


def _code_lane(lane16, half):
    """A lane's offset in a padded code plane's 16-token operand tile: token
    ``lane16``'s row (lane16 * _ROW + (lane16 // 4) * _PAD_BYTES), half
    ``half``'s 16 B, as one shifted sum (LLVM keeps the three terms of the plain
    sum live as three VGPRs through the walk)."""
    assert _ROW == 4 * 16 and _PAD_ROWS == 4 and _PAD_BYTES == 16
    return ((lane16 << 2) + (lane16 >> 2) + half) << 4


def _rows_operand_v3(mem, plane, scale_plane, n, lane16, code_lane):
    """``_rows_operand`` (pa_sparse_prefill_nvfp4_v2) over a padded code plane:
    token t's row at t * _ROW + (t // _PAD_ROWS) * _PAD_BYTES. The lane's part
    of the offset is ``code_lane`` (``_code_lane``), n's folds into the LDS
    offset. The code loads state their 16-B alignment: from the element type
    alone (4 B), LLVM proved it for the K tiles but split the early V
    quarter's into ds_load_2addr_b32 pairs."""
    row = plane + code_lane + n * (16 * _ROW + _PAD_TILE)
    words = []
    for j in range_constexpr(2):
        at = fx.add_offset(mem.base, row + j * 32)
        ptr = fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Shared, 16)
        frag = fx.ptr_load(
            fx.recast_iter(ptr, at), result_type=fx.Vector.make_type(4, fx.Int32)
        )
        words.extend([frag[i] for i in range_constexpr(4)])
    sc = mem.load(scale_plane + (n * 16 + lane16) * _SROW, fx.Int64, 1)[0]
    return fx.Vector.from_elements(words, dtype=fx.Int32), sc


def _tdm_padded(mem, ptr, offset, shared_offset, shape, strides, extents):
    """``Gfx1250Memory.tdm_copy`` (pa_decode op_lds) of a code plane, or of a
    K/V pair of them (``shape`` (2, n)), into the padded LDS layout: the tiled
    TDM atom reads the pad interval and amount off the LDS layout (_PAD_BYTES
    after every _PAD_ROWS token rows), and the extents still clamp per element."""
    group = _PAD_ROWS * _ROW // 2
    padded = (_PAD_ROWS * _ROW + _PAD_BYTES) // 2
    groups = shape[-1] // group
    assert len(shape) in (1, 2) and shape[-1] == groups * group
    lds_shape = tuple(shape[:-1]) + ((group, groups),)
    lds_strides = tuple(groups * padded for _ in shape[:-1]) + ((1, padded),)
    size = groups * padded * (shape[0] if len(shape) == 2 else 1)
    gshape = tuple(
        shape[i] if extents[i] is None else extents[i] for i in range(len(shape))
    )
    src = fx.Tensor(
        fx.make_view(
            fx.add_offset(fx.recast_iter(fx.BFloat16, ptr), offset),
            fx.make_layout(gshape, tuple(strides)),
        )
    )
    atom, coord = fx.rocdl.cdna5.make_tiled_tdm_atom(
        fx.rocdl.TensorLoad(),
        src,
        fx.make_layout(lds_shape, lds_strides),
        shape,
        num_warps=1,
    )
    rest = None if len(shape) == 1 else (0, None)
    blk = fx.zipped_divide(coord, shape)[None, rest]
    dst = fx.Tensor(
        fx.make_view(
            mem.pointer(shared_offset, fx.BFloat16),
            fx.make_layout((lds_shape, 1), (lds_strides, size)),
        )
    )
    ts, tg = fx.rocdl.cdna5.tdm_partition(atom, 0, fx.make_layout(1, 1), dst, blk)
    fx.copy(atom, tg[None, 0], ts[None, 0])


def _layout_v3(tq, nb_a, nb_b):
    """Byte offsets of the CTA's LDS regions."""
    entries = tq * TOPK
    # Frames 0 .. nb_a - 1: the A ring. The B rings: wave w's slot j is quarter
    # slot g % 4 of frame b0 + g // 4, g = w * nb_b + j, where b0 is the first A
    # frame free at the last A page (``b_slot``) or, without room there, nb_a.
    frames = nb_a if _b_alias(nb_a, nb_b) else nb_a + nb_b
    vbuf = frames * A_SLOT
    # The union's keys (4 B an entry); once the union is built, a sink of 8 B a
    # thread for the LDS stores of lanes without a word to write.
    keys = vbuf + QUARTERS * V_QUARTER
    upage = keys + 8 * max(entries, THREADS)
    ubound = upage + 4 * entries
    counts = ubound + (entries * _bound_stride(tq) + 15) // 16 * 16
    alist = counts + 16
    items = alist + 8 * entries
    # A wave's items: at most one a page it does not select (an A page's
    # barrier) plus four quarters a page its rows select.
    per_wave = entries + QUARTERS * TOPK * (tq // NWARP)
    # + 32: the walk reads up to three items past the last.
    total = items + NWARP * per_wave * 8 + 32
    return {
        "vbuf": vbuf,
        "keys": keys,
        "upage": upage,
        "ubound": ubound,
        "counts": counts,
        "alist": alist,
        "items": items,
        "per_wave": per_wave,
        "total": (total + 15) // 16 * 16,
    }


def _wmma_f16(a, b, acc):
    """16x16x32 FP16 WMMA, FP32 accumulator (raw ROCDL: Gfx1250Gemm.mma takes
    BF16 or FP8 operands only)."""
    return fx.Vector(
        fx.rocdl.wmma_f32_16x16x32_f16(
            fx.Vector.make_type(8, fx.Float32),
            fx.as_ir_value(a),
            fx.as_ir_value(b),
            fx.as_ir_value(acc),
            modC=_attr("#rocdl<wmma_c_modifier none>"),
            reuseA=False,
            reuseB=False,
        ).result
    )


# How likely an ``_expect`` condition takes its expected value, as the branch
# weight LLVM gets. Every value from 0.85 to 0.95 gives the same final ISA:
# block placement moves a body out of line only above 0.8, and from 0.96 up
# (and with llvm.expect's own 2000:1) the register allocator changes as well:
# v3 tq8 then spills 1-16 VGPRs and runs 100-140 more instructions.
_EXPECTED_P = 0.9


def _expect(cond, value):
    """``cond`` (wave-uniform), marked as usually ``value`` for an ``if`` on
    it, so block placement lays the unlikely body out of line instead of
    making every walk step jump over it: the v3 loops' lazy rebase and
    tail-mask bodies, their uncommon row-pair bodies (see ``run_item``) and
    the A walk's page head then cost the common path a fall-through, and the
    loops' fall-through span shrinks by those bodies (A walk 9,060 -> 3,220
    B, B walk 9,516 -> 4,184 B of final ISA). The instructions and their
    registers do not change, only where the blocks sit and which way their
    branches point. Make the call in the block of its ``if`` (after any
    ``if`` before it): lower-expect drops an expect whose branch sits in a
    later block.
    Raw LLVM dialect: FlyDSL (0.5.2, 0.5.3) has no branch-likelihood API."""
    return fx.Boolean(
        _llvm.intr_expect_with_probability(
            fx.Boolean(cond).ir_value(), fx.Boolean(value).ir_value(), _EXPECTED_P
        )
    )


def _rare(cond):
    """``cond`` marked as rarely true (``_expect(cond, False)``)."""
    return _expect(cond, False)


def _tied(value, reg, after=()):
    """``value`` (an i32 or f32 scalar) unchanged, through an empty inline asm
    that keeps it in a ``reg`` ("s" or "v") register and also reads each
    (operand, register class) of ``after``: LLVM can neither prove the result
    equal to ``value`` (a load at an offset made from it is not merged with one
    made from ``value``) nor compute it before the ``after`` operands. No
    instruction of its own: the result takes the operand's register (a copy
    only where the operand stays live)."""
    # Raw LLVM inline asm: FlyDSL (0.5.2, 0.5.3) has no optimization barrier.
    value = fx.as_ir_value(value)
    return _llvm.inline_asm(
        value.type,
        [value] + [fx.as_ir_value(x) for x, _ in after],
        "",
        f"={reg},0" + "".join(f",{r}" for _, r in after),
        has_side_effects=False,
    )


def _held(p):
    """The FP16 P operand ``p`` unchanged, each dword through an empty inline
    asm LLVM must keep: P converts to FP16 before it. A P that a rare branch
    may recompute meets the recomputed one in a phi, and LLVM folds the two
    FP16 conversions into one after the phi, so the FP32 values (twice the
    VGPRs) would live across the branch instead (v3 tq8: 33 spilled VGPRs)."""
    words = p.bitcast(fx.Int32)
    out = []
    for e in range_constexpr(8):
        # Raw LLVM inline asm: FlyDSL (0.5.2, 0.5.3) has no optimization
        # barrier.
        out.append(
            fx.Int32(
                _llvm.inline_asm(
                    T.i32,
                    [fx.as_ir_value(fx.Int32(words[e]))],
                    "",
                    "=v,0",
                    has_side_effects=True,
                )
            )
        )
    return fx.Vector.from_elements(out, dtype=fx.Int32).bitcast(fx.Float16)


def _head_max_v3(raw, unit, xor16=True):
    """``_head_max`` of pa_sparse_prefill_nvfp4_v2 bit for bit (this lane's head
    maximum over the wave's 32 tokens, in log2 units) on a shorter chain. It is
    the first consumer of the QK WMMA results, so every row quarter waits on it.
    ``reduce(MAX)`` lowers to a serial v_max3 chain behind sNaN canonicalizes;
    a pairwise maxnum tree is 3 levels deep, and ``nnan`` drops the
    canonicalizes: the scores are never NaN (the DMA zero-fills tokens past a
    page's extent, so a score is finite or the tail mask's -inf). A maximum is
    exact in any order (x1.017 on the M3.1 chunks, paired A/B).
    ``xor16=False``: the maximum over this lane's 16 tokens only (no exchange
    with the head's other lane, ``lane ^ 16``), as ``rebase`` tests it."""
    v16 = [raw[e] for e in range_constexpr(16)]
    v8 = [
        fx.maxnumf(v16[2 * e], v16[2 * e + 1], fastmath="nnan")
        for e in range_constexpr(8)
    ]
    v4 = [
        fx.maxnumf(v8[2 * e], v8[2 * e + 1], fastmath="nnan")
        for e in range_constexpr(4)
    ]
    v2 = [
        fx.maxnumf(v4[2 * e], v4[2 * e + 1], fastmath="nnan")
        for e in range_constexpr(2)
    ]
    m = fx.Float32(fx.maxnumf(v2[0], v2[1], fastmath="nnan"))
    if const_expr(xor16):
        m = fx.Float32(fx.maxnumf(m, m.shuffle_xor(16, WAVE), fastmath="nnan"))
    return m * fx.Float32(unit)


def _query_terms_v3(loaded, half):
    """``_query_terms`` of pa_sparse_prefill_nvfp4_v2 bit for bit (a query row's
    two FP8 terms and their E8M0 scales per 16 values), in fewer instructions:
    each term's FP8 conversion applies its 2**-k (the conversion divides by its
    scale operand's power of two) instead of a packed FP32 multiply, and the
    term's value comes off the residual in one FMA (term * -2**k is exact, so it
    rounds as the multiply and the subtraction did). 192 fewer packed multiplies
    a wave at tile_rows 8 (x1.002 on the M3.1 chunks, paired A/B)."""
    operands = [[] for _ in range_constexpr(QUERY_TERMS)]
    scale_words = [fx.Int32(0) for _ in range_constexpr(QUERY_TERMS)]
    for j in range_constexpr(4):
        block = loaded[j].to(fx.Float32)
        amax = fx.math.absf(block).reduce(ReductionOp.MAX)
        exponent = ((_f32_bits(amax) >> 23) & 0xFF) - 127
        residual = block
        for i in range_constexpr(QUERY_TERMS):
            k = fx.max(fx.min(exponent - (7 + 4 * i), fx.Int32(120)), fx.Int32(-120))
            code = _e8m0_pow2(k)
            backs = []
            for h in range_constexpr(2):
                part = fx.Vector.from_elements(
                    [residual[h * 8 + e] for e in range_constexpr(8)],
                    dtype=fx.Float32,
                )
                # Raw ROCDL: Gfx1250Memory.fp8 converts at unit scale only.
                pair = fx.Vector(
                    fx.rocdl.cvt_scalef32_pk8_fp8_f32(
                        T.i32x2, fx.as_ir_value(part), fx.as_ir_value(_pow2(k))
                    )
                )
                operands[i].extend([pair[0], pair[1]])
                if const_expr(i + 1 < QUERY_TERMS):
                    # v2's back conversion (unit E8M0 scales).
                    backs.append(
                        fx.Vector(
                            fx.rocdl.cvt_scale_pk8_f32_fp8(
                                T.vec(8, T.f32),
                                fx.as_ir_value(
                                    fx.Vector.from_elements(
                                        [pair[0], pair[1]], dtype=fx.Int32
                                    )
                                ),
                                fx.as_ir_value(fx.Int32(0x7F7F7F7F)),
                                0,
                            )
                        )
                    )
            scale_words[i] = scale_words[i] | (code << (8 * j))
            if const_expr(i + 1 < QUERY_TERMS):
                quantized = fx.Vector.from_elements(
                    [backs[0][e] for e in range_constexpr(8)]
                    + [backs[1][e] for e in range_constexpr(8)],
                    dtype=fx.Float32,
                )
                residual = fx.Vector(
                    fx.math.fma(
                        quantized,
                        fx.Vector.from_elements(
                            [_pow2(k) * fx.Float32(-1.0)], dtype=fx.Float32
                        ).broadcast_to(16),
                        residual,
                    )
                )
    scales = _query_scales(half, scale_words)
    return [
        (fx.Vector.from_elements(operands[i], dtype=fx.Int32), scales[i])
        for i in range_constexpr(QUERY_TERMS)
    ]


def kernel_name(
    tq, share_min, nb_a, nb_b, waves_per_eu, dbg, tdm_fold="", quant_mx=False
):
    name = (
        f"pa_sparse_prefill_nvfp4_v3_d128_bs128_gqa16_top16_tq{tq}"
        f"_sm{share_min}_a{nb_a}b{nb_b}"
    )
    if tdm_fold:
        name += f"_tf{tdm_fold.replace('-', 'x')}"
    if dbg:
        name += f"_dbg{dbg}"
    if waves_per_eu:
        name += f"_w{waves_per_eu}"
    if quant_mx:
        name += "_mxfp8only"
    return name


# compile_pa_sparse_prefill_nvfp4_v3's options past the call's own arguments
# (tile_rows, softmax_scale, nvfp4_buffers, quant_mx).
OPTIONS = ("share_min", "nb_b", "waves_per_eu", "dbg", "tdm_fold")


def check_options(
    *,
    tile_rows=8,
    nvfp4_buffers=3,
    share_min=4,
    nb_b=2,
    waves_per_eu=3,
    dbg=0,
    tdm_fold="",
):
    """``compile_pa_sparse_prefill_nvfp4_v3``'s options (``tile_rows``,
    ``nvfp4_buffers``, ``nb_b``, ``share_min``, ``waves_per_eu``, ``dbg``,
    ``tdm_fold``) as it keys them; TypeError or ValueError for options it does
    not serve. A caller can check its options with it before choosing a
    kernel, so a bad option fails on any grid."""
    ints = []
    for name, value in (
        ("tile_rows", tile_rows),
        ("nvfp4_buffers", nvfp4_buffers),
        ("nb_b", nb_b),
        ("share_min", share_min),
        ("waves_per_eu", waves_per_eu),
        ("dbg", dbg),
    ):
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise TypeError(f"{name} must be an int")
        ints.append(int(value))
    tq, nb_a, nb_b, share_min, waves_per_eu, dbg = ints
    if tq not in TILE_ROWS:
        raise ValueError(f"tile_rows must be one of {TILE_ROWS}")
    if nb_a not in (2, 3) or nb_b not in (2, 3):
        raise ValueError("nvfp4_buffers and nb_b must be 2 or 3")
    if not 1 <= share_min <= NWARP + 1:
        raise ValueError("share_min must be 1 to 5")
    if waves_per_eu < 0:
        raise ValueError("waves_per_eu must be 0 (no hint) or more")
    if not 0 <= dbg <= 3:
        raise ValueError("dbg must be 0 to 3")
    if not tdm_fold or tdm_fold == "--":
        tdm_fold = ""
    elif (
        not isinstance(tdm_fold, str)
        or len(tdm_fold) != 2
        or set(tdm_fold) - set("kv-")
    ):
        raise ValueError("tdm_fold must be two of 'k'/'v'/'-'")
    return tq, nb_a, nb_b, share_min, waves_per_eu, dbg, tdm_fold


def compile_pa_sparse_prefill_nvfp4_v3(
    *,
    tile_rows=8,
    softmax_scale,
    nvfp4_buffers=3,
    share_min=4,
    nb_b=2,
    waves_per_eu=3,
    quant_mx=False,
    dbg=0,
    tdm_fold="",
):
    """Compile (cached) the row-split reuse kernel. ``launch(query, key, value,
    ks, vs, table, context, output, rows, kv_heads, table_stride, sk_block,
    sq_row, sq_head, pages, quantized_output, output_scale, quant_rows, stream)``
    takes #8459's ``compile_pa_sparse_prefill_nvfp4`` arguments:

    * the BF16 query and output, ``[rows * kv_heads, 16, 128]`` with row
      ``r * kv_heads + h``, strides ``sq_row`` / ``sq_head`` in elements;
    * the NVFP4 K/V code planes and E4M3 scale planes, ``[pages, 1, 128, 64]``
      and ``[pages, 1, 128, 8]`` bytes, ``sk_block`` the scale planes' page stride
      in bytes (a multiple of 16), ``pages`` the cache's page count;
    * the compacted int32 page table (``table_stride`` entries a row) and lengths;
    * ``rows``, the tokens a KV head;
    * with ``quant_mx``, the FP8 values and E8M0 scales, ``[quant_rows *
      kv_heads, 16, 128]`` and ``[quant_rows * kv_heads, 64]`` bytes with row
      ``r * kv_heads + h``, and ``quant_rows`` (``rows`` plus the padded bucket
      rows, tokens a KV head as ``rows``); null pointers otherwise.

    The grid is ``(ceil(rows / tile_rows), kv_heads)``, over ``max(rows,
    quant_rows)`` rows with ``quant_mx``.

    ``tile_rows``: 8 (two rows a wave) or 4 (one). ``share_min``: waves that must
    select a page for the CTA ring (phase A); 1 runs every page there, 5 none.
    ``nvfp4_buffers`` / ``nb_b``: depth of the CTA ring / of each wave's quarter
    ring (``nb_b < nvfp4_buffers``: the B rings take A frames the A walk has
    freed). ``waves_per_eu``: the occupancy hint (0: none). ``tdm_fold``: per
    K/V pair of a B quarter's planes (the codes, then the scales) "k" or "v",
    the lower-addressed plane, which leads one 2-D tensor DMA and takes the
    pair's first slot plane, or "-" (two DMAs); the caller reads it off the
    pointers. "" (or "--"): four DMAs a quarter. ``quant_mx``: store the MXFP8
    output (the module notes) instead of the BF16 rows.
    """
    tq, nb_a, nb_b, share_min, waves_per_eu, dbg, tdm_fold = check_options(
        tile_rows=tile_rows,
        nvfp4_buffers=nvfp4_buffers,
        share_min=share_min,
        nb_b=nb_b,
        waves_per_eu=waves_per_eu,
        dbg=dbg,
        tdm_fold=tdm_fold,
    )
    # A page's K and V planes are published at the previous page's first
    # barrier (its head step's K and V reads then precede its own): page idx's
    # DMA must be issued two pages ahead, i.e. a CTA ring of 3.
    early_v = nb_a == 3
    scale, quant_mx = float(softmax_scale), bool(quant_mx)
    # With 0 or a negative scale, a row with a partial last page comes out NaN
    # (as in v2).
    if not (math.isfinite(scale) and scale > 0):
        raise ValueError("softmax_scale must be positive and finite")
    key = (tq, nb_a, nb_b, share_min, scale, waves_per_eu, dbg, tdm_fold)
    key += (quant_mx,)
    if key in _CACHE:
        return _CACHE[key]
    lay = _layout_v3(tq, nb_a, nb_b)
    # The hash tables (and a word past them for invalid entries) fit the A ring.
    assert 2 * HASH_SLOTS * 4 + 4 <= nb_a * A_SLOT and HASH_SLOTS >= 2 * THREADS
    rpw = tq // NWARP
    entries = tq * TOPK
    ub = _bound_stride(tq)
    per_wave = lay["per_wave"]
    assert entries <= THREADS and lay["total"] <= 327680
    # A folded pair's second plane lands one packed row after its first.
    assert A_SLOT == NWARP * B_SLOT
    # B slot plane offsets: a folded pair's lower-addressed plane takes the
    # pair's first plane.
    fold = tdm_fold or "--"
    b_dmas = sum(1 if lead != "-" else 2 for lead in fold)
    b_k, b_v = (_QPLANE, 0) if fold[0] == "v" else (0, _QPLANE)
    b_ks, b_vs = (
        (B_PLANE_VS, B_PLANE_KS) if fold[1] == "v" else (B_PLANE_KS, B_PLANE_VS)
    )
    # A name, not lay["total"]: linters read a string in an annotation as a
    # forward reference.
    lds_words = lay["total"] // 4

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.Int32, lds_words, 16]

    unit = scale * LOG2E
    # rebase's lane test is exact for a finite positive scale only (see rebase).
    lane_max = 0.0 < unit < float("inf")
    # The A walk's next item word is made uniform in a step's body (see the A
    # walk): on two rows a wave, whose run_item sets it on every path.
    word_in_body = rpw == 2 and dbg != 1
    # The query rows pass through the shared V buffer (see load_q).
    assert tq * Q_ROW_BYTES <= QUARTERS * V_QUARTER

    @flyc.kernel(
        name=kernel_name(
            tq, share_min, nb_a, nb_b, waves_per_eu, dbg, tdm_fold, quant_mx
        ),
        known_block_size=(THREADS, 1, 1),
    )
    def kernel(
        query: fx.Pointer,
        key: fx.Pointer,
        value: fx.Pointer,
        ks: fx.Pointer,
        vs: fx.Pointer,
        table: fx.Pointer,
        context: fx.Pointer,
        output: fx.Pointer,
        rows: fx.Int32,
        kv_heads: fx.Int32,
        table_stride: fx.Int32,
        sk_block: fx.Int32,
        sq_row: fx.Int32,
        sq_head: fx.Int32,
        pages: fx.Int32,
        quantized_output: fx.Pointer,
        output_scale: fx.Pointer,
        quant_rows: fx.Int32,
    ):
        # FlyDSL has no wave-priority API: raw ROCDL s_setprio (see PRIO_A).
        fx.rocdl.s_setprio(PRIO_PROLOGUE)

        def uniform(value):
            """A wave-uniform value in an SGPR."""
            # Raw ROCDL readfirstlane: FlyDSL (0.5.2, 0.5.3) has no stable
            # wave-uniform read. fx.coop.warp_broadcast(value, 0) gives
            # v_readlane_b32 instead and 33 (the wave index) / 36 (the other
            # reads) more instructions in the final ISA of the tq8 build.
            return fx.Int32(fx.rocdl.readfirstlane(T.i32, value))

        def ballot(cond):
            """The wave's lane mask of ``cond``."""
            # Raw ROCDL ballot: FlyDSL (0.5.2, 0.5.3) has no stable ballot
            # (fx.gpu and fx.coop expose none).
            return fx.Int32(fx.rocdl.ballot(T.i32, cond))

        tid = fx.Int32(gpu.thread_id("x"))
        warp = uniform(tid // WAVE)
        lane = tid % WAVE
        lane16, half = lane % 16, lane // 16
        code_lane = _code_lane(lane16, half)
        tile = fx.Int32(gpu.block_id("x"))
        kvh = fx.Int32(gpu.block_id("y"))
        storage = fx.SharedAllocator().allocate(SharedStorage).peek()
        mem = _Lds(fx.recast_iter(fx.Uint8, storage.buf.ptr))

        def lds_load(offset, dtype, n=1):
            return mem.load(offset, dtype, n)

        def lds_store(offset, value, dtype):
            mem.store(offset, value, dtype)

        def tdm(*args):
            mem.tdm_copy(*args)

        def tdm_codes(*args):
            """``tdm`` of K/V codes into the padded planes (its width and row
            stride, the packed layout's, give way to the padding)."""
            _tdm_padded(mem, *args[:6])

        table_i32 = fx.recast_iter(fx.Int32, table)
        context_i32 = fx.recast_iter(fx.Int32, context)

        def load_q(tile_rows_of_wave):
            """This wave's query rows (tile rows ``tile_rows_of_wave``)."""
            query_bf16 = fx.recast_iter(fx.BFloat16, query)
            q_loaded = []
            for r in range_constexpr(rpw):
                row = tile * tq + tile_rows_of_wave[r]
                seq = (row < rows).select(row * kv_heads + kvh, fx.Int32(0))
                qbase = fx.Int64(seq) * sq_row + lane16 * sq_head
                q_loaded.append(
                    [
                        fx.Vector(
                            fx.ptr_load(
                                fx.add_offset(query_bf16, qbase + j * 32 + half * 16),
                                result_type=fx.Vector.make_type(16, fx.BFloat16),
                            )
                        )
                        for j in range_constexpr(4)
                    ]
                )
            return q_loaded

        def union_barrier():
            """Publishes the union's LDS words with a fence over LDS only:
            gpu.barrier()'s workgroup fence also waits for every global load
            and store in flight (s_wait_loadcnt / storecnt 0), which none of
            the union's words depends on."""
            gpu.barrier(address_spaces=_attr("[#gpu.address_space<workgroup>]"))

        # ---- the union of the tile's page tables (as pa_sparse_prefill_nvfp4_v2) ----
        e_row = tid // TOPK
        e_slot = tid % TOPK
        g_row = tile * tq + e_row
        e_live = (tid < entries) & (g_row < rows)
        e_seq = e_live.select(g_row * kv_heads + kvh, fx.Int32(0))
        e_ctx = fx.Int32(context_i32[e_seq])
        # 64-bit: rows * kv_heads * table_stride may pass 2**31 entries.
        e_page = fx.Int32(table_i32[fx.Int64(e_seq) * table_stride + e_slot])
        # The query rows of tile rows w * rpw .. load with the tables (see
        # load_q's callers below).
        q_fixed = load_q([warp * rpw + r for r in range_constexpr(rpw)])
        # The table and context rows of tile + PREFETCH_TILES into the cache
        # (a lane's own entry past the last tile): CTAs start in tile order, so
        # that tile's CTA finds them there. Raw ROCDL: FlyDSL's L2 prefetch
        # helper (tdm_ops.l2_prefetch_tile) takes a 2-D tensor tile, not
        # per-lane addresses.
        p_row = (tile + PREFETCH_TILES) * tq + e_row
        p_seq = (e_live & (p_row < rows)).select(p_row * kv_heads + kvh, e_seq)
        for p_ptr in (
            fx.add_offset(table_i32, fx.Int64(p_seq) * table_stride + e_slot),
            fx.add_offset(context_i32, p_seq),
        ):
            fx.rocdl.global_prefetch(
                fx.as_ir_value(fx.to_llvm_ptr(p_ptr)),
                cache_policy=_attr(f"{_PREFETCH_SCOPE} : i32"),
            )
        if const_expr(rpw == 2):
            # And its query rows: 2 128-B lines a (row, head), 256 a tile, 2 a
            # thread (past the last row: row 0's). Only at tile_rows 8: the
            # lines cover 8 rows.
            query_pf = fx.recast_iter(fx.BFloat16, query)
            for k in range_constexpr(2):
                qline = tid + k * THREADS
                q_r = qline // (2 * 16)
                q_h = (qline // 2) % 16
                q_row = (tile + PREFETCH_TILES) * tq + q_r
                q_seq = (q_row < rows).select(q_row * kv_heads + kvh, kvh)
                fx.rocdl.global_prefetch(
                    fx.as_ir_value(
                        fx.to_llvm_ptr(
                            fx.add_offset(
                                query_pf,
                                fx.Int64(q_seq) * sq_row
                                + q_h * sq_head
                                + (qline % 2) * 64,
                            )
                        )
                    ),
                    cache_policy=_attr(f"{_QUERY_PREFETCH_POLICY} : i32"),
                )
        e_bound = fx.max(fx.Int32(0), fx.min(fx.Int32(PAGE), e_ctx - e_slot * PAGE))
        e_live = e_live & (e_page >= 0) & (e_page < pages)
        e_bound = e_live.select(e_bound, fx.Int32(0))
        e_valid = e_bound > 0
        e_key = e_valid.select(e_page, fx.Int32(-1))
        if tid < entries:
            lds_store(
                lay["keys"] + tid * 4,
                fx.Vector.from_elements([e_key], dtype=fx.Int32),
                fx.Int32,
            )
        zero_words = entries * ub // 4
        for i in range_constexpr((zero_words + THREADS - 1) // THREADS):
            w = i * THREADS + tid
            if w < zero_words:
                lds_store(
                    lay["ubound"] + w * 4,
                    fx.Vector.from_elements([fx.Int32(0)], dtype=fx.Int32),
                    fx.Int32,
                )
        # Both hash tables "none" (see HASH_LOG2).
        for i in range_constexpr(2 * HASH_SLOTS // (THREADS * 4)):
            lds_store(
                (i * THREADS + tid) * 16,
                fx.Vector.filled(4, 0x7FFFFFFF, fx.Int32),
                fx.Int32,
            )
        union_barrier()

        # The first entry with this lane's key, where both hash tables miss
        # (see below): scanned from the last entry to the first, one select a
        # key (the last match is the lowest index).
        # Testing "no match yet" in a forward scan puts a compare -> SGPR ->
        # scalar AND -> select chain in every one of the 128 steps. The selects
        # form four chains, one per key position of a 4-key load, and the
        # lowest index is the minimum of theirs: in one chain every step waits
        # for the previous select. An entry's first match is at or below it,
        # so wave w scans only the entries below WAVE * (w + 1), one
        # wave-uniform branch per WAVE entries (x1.006 on the M3.1 chunks with
        # the dead-chunk branches below, paired A/B).
        def scan_keys(blk, firsts):
            """firsts[e] past entries blk * WAVE .. (blk + 1) * WAVE - 1."""
            firsts = list(firsts)
            for i in range_constexpr(WAVE // 4):
                c = (blk + 1) * (WAVE // 4) - 1 - i
                keys4 = lds_load(lay["keys"] + c * 16, fx.Int32, 4)
                for j in range_constexpr(4):
                    e = 3 - j
                    firsts[e] = (keys4[e] == e_key).select(
                        fx.Int32(c * 4 + e), firsts[e]
                    )
            return firsts

        def scan_first():
            firsts = [fx.Int32(entries) for _ in range_constexpr(4)]
            n_blocks = entries // WAVE
            for i in range_constexpr(n_blocks):
                blk = n_blocks - 1 - i
                if const_expr(blk > 0):
                    if warp >= blk:
                        firsts = scan_keys(blk, firsts)
                else:
                    firsts = scan_keys(blk, firsts)
            first = firsts[0]
            for e in range_constexpr(1, 4):
                first = fx.min(first, firsts[e])
            return first

        # The hash tables (see HASH_LOG2): when the entry a slot of this key
        # holds has this key, it is the key's first entry. Wave w's scan ran
        # over the entries below WAVE * (w + 1), so wave 3 scanned all of them
        # while the others waited at the next barrier; the lookup costs every
        # wave two LDS atomics, a barrier and four LDS loads (x1.0058 on the
        # M3.1 chunks, paired A/B; random picks x1.0034). A wave scans only
        # when a lane's key misses in both tables.
        t2 = HASH_SLOTS * 4
        slots = [
            ((e_key * fx.Int32(m)) >> (32 - HASH_LOG2)) & (HASH_SLOTS - 1)
            for m in _HASH_MUL
        ]
        for at in (slots[0] * 4, t2 + slots[1] * 4):
            fx.atomic_min(
                mem.pointer(e_valid.select(at, fx.Int32(2 * t2)), fx.Int32),
                tid,
                syncscope="workgroup",
            )
        union_barrier()
        # An invalid entry's slot may hold "none": clamp its index.
        c1 = fx.min(lds_load(slots[0] * 4, fx.Int32)[0], fx.Int32(entries - 1))
        c2 = fx.min(lds_load(t2 + slots[1] * 4, fx.Int32)[0], fx.Int32(entries - 1))
        k1 = lds_load(lay["keys"] + c1 * 4, fx.Int32)[0]
        k2 = lds_load(lay["keys"] + c2 * 4, fx.Int32)[0]
        first = (k1 == e_key).select(c1, (k2 == e_key).select(c2, fx.Int32(entries)))
        miss = e_valid & (k1 != e_key) & (k2 != e_key)
        if ballot(miss) != fx.Int32(0):
            first = scan_first()
        is_rep = e_valid & (first == tid)
        rep_mask = ballot(is_rep)
        # Each wave publishes its representatives' mask; an entry's union index
        # (the representatives before its first entry) then comes from the four
        # masks, where an index table written by the representatives would take
        # an LDS round trip and a barrier of its own.
        if lane == 0:
            lds_store(
                lay["counts"] + warp * 4,
                fx.Vector.from_elements([rep_mask], dtype=fx.Int32),
                fx.Int32,
            )
        union_barrier()
        reps = lds_load(lay["counts"], fx.Int32, 4)
        sizes = [fx.Int32(fx.ctpop(reps[w])) for w in range_constexpr(NWARP)]
        n_union = uniform(sizes[0] + sizes[1] + sizes[2] + sizes[3])
        # first >= 0: a shift and a mask, not a signed division.
        f_wave = first >> (WAVE.bit_length() - 1)
        f_mask = reps[0]
        f_base = fx.Int32(0)
        for w in range_constexpr(1, NWARP):
            later = f_wave >= w
            f_mask = later.select(reps[w], f_mask)
            f_base = f_base + later.select(sizes[w - 1], fx.Int32(0))
        u_first = f_base + fx.Int32(
            fx.ctpop(f_mask & ((fx.Int32(1) << (first & (WAVE - 1))) - 1))
        )
        # From here on every LDS store is unconditional: a lane without a word
        # to write stores it to its own 8 B of the keys' region (dead once the
        # union is built). An if around a store is an exec-mask branch, and each
        # one is a compare -> SGPR -> s_and_saveexec -> branch chain.
        sink = lay["keys"] + tid * 8
        lds_store(
            is_rep.select(lay["upage"] + u_first * 4, sink + 4),
            fx.Vector.from_elements([e_page], dtype=fx.Int32),
            fx.Int32,
        )
        lds_store(
            e_valid.select(lay["ubound"] + u_first * ub + e_row, sink),
            fx.Vector.from_elements([e_bound.to(fx.Int8)], dtype=fx.Int8),
            fx.Int8,
        )
        if const_expr(rpw > 1):
            # The pairing below may give these rows to other waves: they
            # pass through the shared V buffer, unused until the first A
            # page's V (stored before this barrier, read after the pairing).
            for r in range_constexpr(rpw):
                q_row = lay["vbuf"] + (warp * rpw + r) * Q_ROW_BYTES + lane * 16
                for j in range_constexpr(4):
                    words = q_fixed[r][j].bitcast(fx.Int32)
                    for c in range_constexpr(2):
                        lds_store(
                            q_row + (2 * j + c) * Q_SLICE,
                            fx.Vector.from_elements(
                                [words[4 * c + e] for e in range_constexpr(4)],
                                dtype=fx.Int32,
                            ),
                            fx.Int32,
                        )
        union_barrier()

        def below(mask):
            """Set bits of ``mask`` under this lane."""
            # Raw ROCDL mbcnt_lo: fx.gpu.lane_id counts every lane below, and
            # fx.ctpop(mask & ((1 << lane) - 1)) costs 77 more instructions in
            # the final ISA of the tq8 build (v_bcnt and shifts for v_mbcnt).
            return fx.Int32(
                fx.rocdl.mbcnt_lo(
                    fx.Int32.ir_type, mask.ir_value(), fx.Int32(0).ir_value()
                )
            )

        # Union page k * WAVE + lane's row bounds (one byte a tile row).
        n_chunks = (entries + WAVE - 1) // WAVE
        bounds_w = []
        for k in range_constexpr(n_chunks):
            u = k * WAVE + lane
            raw = lds_load(lay["ubound"] + u * ub, fx.Int32, ub // 4)
            bounds_w.append(
                [
                    (u < n_union).select(raw[i], fx.Int32(0))
                    for i in range_constexpr(ub // 4)
                ]
            )

        def row_bound(bw, t):
            """Tile row ``t``'s bound on this lane's page (``t`` constant or
            uniform)."""
            if const_expr(isinstance(t, int)):
                return (bw[t // 4] >> (8 * (t % 4))) & 0xFF
            word = bw[0]
            for i in range_constexpr(1, ub // 4):
                word = (t >= 4 * i).select(bw[i], word)
            return (word >> ((t & 3) << 3)) & 0xFF

        # ---- the row -> wave pairing (tile_rows 8) ----
        # A row's softmax state lives in one wave, so its phase-B quarters (on
        # pages fewer than share_min waves select) run there, and the CTA lasts
        # until its slowest wave's B walk ends. The rows are paired so that the
        # waves' B walks are even: by each row's pages that fewer than
        # share_min rows select (B under any pairing), wave w takes the w-th
        # fewest and the w-th most (LPT). On a union of more than 2 * WAVE
        # pages (picks too spread for phase A) the pairing gains nothing and
        # its count would only lengthen the prologue: rows w and 7 - w. Every
        # wave derives the same map from the same bounds (no barrier); it
        # lives in SGPRs. Padded rows count 0 and are never stored.
        if const_expr(rpw == 1):
            pairs = None
            my_rows = [warp]
        else:
            assert tq == 8

            def add_private_pages(bw, totals):
                """totals[t] + row t's pages on this chunk that fewer than
                share_min rows select."""
                rb = [row_bound(bw, t) for t in range_constexpr(tq)]
                nz = [rb[t] != 0 for t in range_constexpr(tq)]
                n_rows = fx.Int32(0)
                for t in range_constexpr(tq):
                    n_rows = n_rows + nz[t].select(fx.Int32(1), fx.Int32(0))
                private = n_rows < share_min
                return [
                    totals[t] + fx.Int32(fx.ctpop(ballot(private & nz[t])))
                    for t in range_constexpr(tq)
                ]

            def lpt_order():
                """The rows by their private pages (then by index)."""
                counts_r = [fx.Int32(0) for _ in range_constexpr(tq)]
                for k in range_constexpr(2):
                    if n_union > k * WAVE:
                        counts_r = add_private_pages(bounds_w[k], counts_r)
                keys_r = [(counts_r[t] << 3) | t for t in range_constexpr(tq)]
                for i, j in _SORT8:
                    keys_r[i], keys_r[j] = (
                        fx.min(keys_r[i], keys_r[j]),
                        fx.max(keys_r[i], keys_r[j]),
                    )
                return [key_r & 7 for key_r in keys_r]

            srt = [fx.Int32(t) for t in range_constexpr(tq)]
            if n_union <= 2 * WAVE:
                srt = lpt_order()
            pairs = [(srt[w], srt[tq - 1 - w]) for w in range_constexpr(NWARP)]
            my_rows = []
            for r in range_constexpr(rpw):
                row_r = pairs[0][r]
                for w in range_constexpr(1, NWARP):
                    row_r = (warp == w).select(pairs[w][r], row_r)
                my_rows.append(uniform(row_r))

        # This wave's query rows: loaded at the kernel start for tile rows
        # w * rpw .., and through the shared V buffer for the rows the pairing
        # gave it. Loaded from memory only now, their latency sat between the
        # list build and the query terms (x1.0045 on the M3.1 chunks with the
        # spill-free epilogue below, paired A/B; with the epilogue's spill
        # kept, the A loop's allocation shifts and it loses 2%).
        if const_expr(rpw > 1):
            q_loaded = []
            for r in range_constexpr(rpw):
                q_row = lay["vbuf"] + my_rows[r] * Q_ROW_BYTES + lane * 16
                vecs = []
                for j in range_constexpr(4):
                    lo = lds_load(q_row + 2 * j * Q_SLICE, fx.Int32, 4)
                    hi = lds_load(q_row + (2 * j + 1) * Q_SLICE, fx.Int32, 4)
                    vecs.append(
                        fx.Vector.from_elements(
                            [lo[e] for e in range_constexpr(4)]
                            + [hi[e] for e in range_constexpr(4)],
                            dtype=fx.Int32,
                        ).bitcast(fx.BFloat16)
                    )
                q_loaded.append(vecs)
        else:
            q_loaded = q_fixed

        def a_desc(page, top, frame, count=_TDM_VALID):
            """The tensor DMA descriptor of this wave's plane of A page
            (``page``, its largest bound ``top``) into the ring frame at LDS
            offset ``frame``: the plane's tokens past ``top`` zero-filled
            (``count`` 0: a NULL tensor, which copies nothing)."""
            addr = a_ptr + fx.Int64(page) * a_page_bytes
            group0 = [
                fx.Int32(count),
                a_lds + frame,
                fx.Int32(addr),
                fx.Int32(addr >> 32) | _TDM_IMAGE,
            ]
            # tensor_dim0 = top * (row // 2) BF16 elements in bits 79:48;
            # ``top`` is a byte (a maximum of row bounds), so it fits word 1's
            # upper half and word 2 is zero.
            group1 = [a_config, top << a_extent_shift, fx.Int32(0), a_tile]
            group1 += [fx.Int32(0)] * 4
            return tdm_ops.TDMDescriptor2D(
                fx.Vector.from_elements(group0, dtype=fx.Int32),
                fx.Vector.from_elements(group1, dtype=fx.Int32),
            )

        def stage_a(i, entry=None):
            """Wave w DMAs plane w of A page ``i`` (tokens past the page's
            largest bound zero-filled)."""
            if const_expr(entry is None):
                entry = lds_load(lay["alist"] + i * 8, fx.Int32, 2)
            desc = a_desc(uniform(entry[0]), uniform(entry[1]), (i % nb_a) * A_SLOT)
            tdm_ops.tensor_load_2d(desc)

        # A page of a scale plane in BF16 elements (the DMA's unit). The caller
        # keeps the stride a multiple of 16 B, so halving it first is exact and
        # spares the page DMAs a 64-bit signed division.
        scale_page = fx.Int64(sk_block >> 1)

        # ---- the A ring's page DMAs: wave w loads plane w of every A page ----
        # The plane's constants are chosen here once, by selects on the
        # wave-uniform wave index (SGPRs): its global base and bytes a page,
        # LDS plane and the descriptor fields that tell a code plane (padded
        # rows, see _PAD_ROWS) from a scale plane (packed). Staging a page is
        # then one short SALU chain into one tensor DMA, the same descriptor
        # words as the tiled TDM atom gives each plane (``_tdm_padded``, the
        # codes; ``tdm``, the scales), where four ``if warp == w`` compare
        # and branch pairs ran on the A page head's lockstep path. The tiled
        # atom and tdm_ops.make_tensor_descriptor_2d fix the tile shape and
        # the LDS padding at trace time, so the descriptor words are packed
        # here (tdm_ops.tensor_load_2d issues them).
        a_planes = (
            (key, 0, _ROW),
            (value, A_PLANE_V, _ROW),
            (ks, A_PLANE_KS, _SROW),
            (vs, A_PLANE_VS, _SROW),
        )

        def wave_pick(values):
            """values[warp] (wave-uniform: s_cselect, no branch)."""
            mine = values[0]
            for w in range_constexpr(1, NWARP):
                mine = (warp == w).select(values[w], mine)
            return mine

        a_ptr = wave_pick([fx.Int64(fx.ptrtoint(ptr)) for ptr, _, _ in a_planes])
        a_page_bytes = wave_pick(
            [
                fx.Int64(PAGE * _ROW) if row == _ROW else scale_page * 2
                for _, _, row in a_planes
            ]
        )
        a_lds = fx.Int32(fx.ptrtoint(mem.base)) + wave_pick(
            [fx.Int32(plane) for _, plane, _ in a_planes]
        )
        a_config = wave_pick(
            [fx.Int32(_tdm_config(row == _ROW)) for _, _, row in a_planes]
        )
        a_tile = wave_pick(
            [fx.Int32((PAGE * row // 2) << 16) for _, _, row in a_planes]
        )
        a_extent_shift = wave_pick(
            [fx.Int32(16 + (row // 2).bit_length() - 1) for _, _, row in a_planes]
        )
        # A pages that chunk 0's list build staged (see chunk_lists).
        a_early = []

        # ---- the A list (shared) and this wave's item list ----
        # Every wave derives the same A list from the union (and writes the same
        # words), so no barrier publishes it; the items are the wave's own.
        items_w = lay["items"] + warp * (per_wave * 8)

        def put_items(count, at, page, info, slot_of):
            """Items ``at + t`` = (page, info | t << _Q_SHIFT | slot_of(t, at +
            ...)) for t < ``count`` (0..4 a lane), packed in lane order; returns
            ``at`` past them."""
            masks = [ballot(count > t) for t in range_constexpr(QUARTERS)]
            prefix = below(masks[0])
            total = fx.Int32(fx.ctpop(masks[0]))
            for t in range_constexpr(1, QUARTERS):
                prefix = prefix + below(masks[t])
                total = total + fx.Int32(fx.ctpop(masks[t]))
            for t in range_constexpr(QUARTERS):
                pos = at + prefix + t
                word = info | (t << _Q_SHIFT) | slot_of(t, pos)
                if const_expr(t == 0):
                    word = word | (1 << _HEAD_SHIFT)
                lds_store(
                    (count > t).select(items_w + pos * 8, sink),
                    fx.Vector.from_elements([page, word], dtype=fx.Int32),
                    fx.Int32,
                )
            return at + total

        def chunk_lists(k, n_a, n_ai):
            """Union chunk k's A list words and A items: returns n_a and n_ai past
            them, and per lane its page's B quarters (0 on an A page), the page
            and its row bounds for the B items."""
            u = k * WAVE + lane
            live = u < n_union
            page = union_pages[k]
            bw = bounds_w[k]
            count = fx.Int32(0)
            if const_expr(pairs is None):
                for w in range_constexpr(NWARP):
                    at = w * rpw
                    mask = (1 << (8 * rpw)) - 1
                    sel = ((bw[at // 4] >> (8 * (at % 4))) & mask) != 0
                    count = count + sel.select(fx.Int32(1), fx.Int32(0))
            else:
                for a, b in pairs:
                    sel = (row_bound(bw, a) | row_bound(bw, b)) != 0
                    count = count + sel.select(fx.Int32(1), fx.Int32(0))
            top_all = fx.Int32(0)
            for t in range_constexpr(tq):
                top_all = fx.max(top_all, (bw[t // 4] >> (8 * (t % 4))) & 0xFF)
            if const_expr(pairs is None):
                word = bw[0]
                for i in range_constexpr(1, ub // 4):
                    word = (warp * rpw >= 4 * i).select(bw[i], word)
                shift = (warp * rpw % 4) * 8
                mine = [(word >> (shift + 8 * r)) & 0xFF for r in range_constexpr(rpw)]
            else:
                mine = [row_bound(bw, my_rows[r]) for r in range_constexpr(rpw)]
            top_mine = mine[0]
            for r in range_constexpr(1, rpw):
                top_mine = fx.max(top_mine, mine[r])
            quarters = (top_mine + (_TOKENS - 1)) // _TOKENS
            bounds_info = mine[0]
            for r in range_constexpr(1, rpw):
                bounds_info = bounds_info | (mine[r] << (8 * r))
            is_a = live & (count >= share_min)
            a_mask = ballot(is_a)
            a_idx = n_a + below(a_mask)
            lds_store(
                is_a.select(lay["alist"] + a_idx * 8, sink),
                fx.Vector.from_elements([page, top_all], dtype=fx.Int32),
                fx.Int32,
            )
            # Every A page is at least one item (its barrier), quarters past the
            # wave's rows none.
            a_count = is_a.select(fx.max(quarters, fx.Int32(1)), fx.Int32(0))
            # A page a_idx's quarter t: frame a_idx % nb_a, slot t.
            a_frame = ((a_idx % nb_a) << _FRAME_SHIFT) | (a_idx << _IDX_SHIFT)
            # Wave w dequantizes quarter w if some row of the tile reaches it.
            dq = (top_all > warp * _TOKENS).select(fx.Int32(1), fx.Int32(0))
            a_frame = a_frame | (dq << _DQ_SHIFT)
            n_ai = put_items(
                a_count,
                n_ai,
                page,
                bounds_info | a_frame,
                lambda t, pos: fx.Int32(t << _SLOT_SHIFT),
            )
            n_a = n_a + fx.Int32(fx.ctpop(a_mask))
            if const_expr(k == 0 and dbg != 3):
                # The ring's first pages, as far as chunk 0 holds them (A page
                # t is the t-th set lane of its A mask), stage here from its
                # registers, before the item lists, instead of from the A list
                # in LDS after them (x1.0025 on the M3.1 chunks, paired A/B).
                n0 = fx.Int32(fx.ctpop(a_mask))
                a_early.append(n0)
                rest = a_mask
                for ahead in range_constexpr(nb_a - 1):
                    if n0 > ahead:
                        at = fx.Int32(fx.cttz(rest))
                        # Raw ROCDL readlane (a uniform lane, into SGPRs):
                        # fx.coop.warp_broadcast(x, at) moves a runtime lane
                        # with ds_bpermute_b32, 44 more instructions in the
                        # final ISA of the tq8 build.
                        stage_a(
                            ahead,
                            [
                                fx.Int32(fx.rocdl.readlane(T.i32, page, at)),
                                fx.Int32(fx.rocdl.readlane(T.i32, top_all, at)),
                            ],
                        )
                    if const_expr(ahead + 1 < nb_a - 1):
                        rest = rest & (rest - fx.Int32(1))
            is_b = live & (count < share_min)
            return n_a, n_ai, is_b.select(quarters, fx.Int32(0)), page, bounds_info

        n_a = fx.Int32(0)
        n_ai = fx.Int32(0)
        b_pending = []
        # The union's pages, every chunk's read before the first list store
        # (the bounds were read for the pairing).
        union_pages = [
            lds_load(lay["upage"] + (k * WAVE + lane) * 4, fx.Int32, 1)[0]
            for k in range_constexpr(n_chunks)
        ]
        for k in range_constexpr(n_chunks):
            # Chunk k >= 1 holds union pages only if n_union > k * WAVE (on the
            # M3.1 picks only chunk 0 does): its whole list build (ballots,
            # counts, words and stores of its A list, A items and, after the
            # loop, B items) sits behind one wave-uniform branch, so a dead
            # chunk issues none of it (x1.005 on the M3.1 chunks, paired A/B).
            if const_expr(k == 0):
                n_a, n_ai, b_cnt, b_page, b_info = chunk_lists(k, n_a, n_ai)
                b_pending.append((b_cnt, b_page, b_info, None))
            else:
                live_chunk = n_union > k * WAVE
                b_cnt = fx.Int32(0)
                b_page = fx.Int32(0)
                b_info = fx.Int32(0)
                if live_chunk:
                    n_a, n_ai, b_cnt, b_page, b_info = chunk_lists(k, n_a, n_ai)
                b_pending.append((b_cnt, b_page, b_info, live_chunk))

        # The B rings' first frame: with room, the frames of A pages n_a - nb_a
        # onward, free once every wave passed the last A page's barrier, where
        # the first B items are staged.
        if const_expr(_b_alias(nb_a, nb_b)):
            b_frame = n_a % nb_a
        else:
            b_frame = fx.Int32(nb_a)

        def b_slot(t, pos):
            """B item ``pos``: ring slot (pos - n_ai) % nb_b of this wave."""
            g = warp * nb_b + (pos - n_ai) % nb_b
            frame = b_frame + (g >> 2)
            if const_expr(_b_alias(nb_a, nb_b)):
                frame = frame % nb_a
            return (frame << _FRAME_SHIFT) | ((g & 3) << _SLOT_SHIFT)

        n_items = n_ai
        for b_count, page, bounds_info, live_chunk in b_pending:
            if const_expr(live_chunk is None):
                n_items = put_items(b_count, n_items, page, bounds_info, b_slot)
            else:
                if live_chunk:
                    n_items = put_items(b_count, n_items, page, bounds_info, b_slot)
        n_a = uniform(n_a)
        n_ai = uniform(n_ai)
        n_items = uniform(n_items)
        if const_expr(dbg == 2):
            # Debug: prologue and epilogue only (no page walk).
            n_a = fx.Int32(0) * n_a
            n_ai = fx.Int32(0) * n_ai
            n_items = fx.Int32(0) * n_items

        def planes(info):
            """LDS offsets of an A item's K, V, K-scale and V-scale rows."""
            frame = ((info >> _FRAME_SHIFT) & 7) * A_SLOT
            slot = (info >> _SLOT_SHIFT) & (QUARTERS - 1)
            p_k = frame + slot * _QPLANE
            p_ks = frame + A_PLANE_KS + slot * (_TOKENS * _SROW)
            return p_k, p_k + A_PLANE_V, p_ks, p_ks + PAGE * _SROW

        def b_base(info):
            """LDS offset of a B item's quarter slot."""
            frame = ((info >> _FRAME_SHIFT) & 7) * A_SLOT
            return frame + ((info >> _SLOT_SHIFT) & (QUARTERS - 1)) * B_SLOT

        def planes_b(info):
            """LDS offsets of a B item's K, V, K-scale and V-scale rows."""
            base = b_base(info)
            return base + b_k, base + b_v, base + b_ks, base + b_vs

        # ---- page DMA ----
        # A folded pair's lower-addressed plane leads its 2-D DMA: (leading
        # pointer, row stride in BF16 elements), once a CTA in SALU.
        fold_pairs = []
        for lead, pair in zip(fold, ((key, value), (ks, vs))):
            near, far = pair[::-1] if lead == "v" else pair
            gap = fx.Int64(fx.ptrtoint(far)) - fx.Int64(fx.ptrtoint(near))
            fold_pairs.append((near, far, gap >> 1))

        def stage_b(page, info):
            """This wave's DMAs of B item (page, info) into its quarter slot
            (v2's ``stage`` with the item's quarter for the wave's): per K/V
            pair of planes one 2-D DMA when folded, else two."""
            quarter = (info >> _Q_SHIFT) & (QUARTERS - 1)
            top = info & 0xFF
            for r in range_constexpr(1, rpw):
                top = fx.max(top, (info >> (8 * r)) & 0xFF)
            # The quarter's tokens to fetch (the rest zero-fill). No upper clamp:
            # an extent past the tile reads the same tile, and a min/max pair of
            # this uniform value becomes v_med3_i32 (no SALU form), which drags
            # every descriptor word through VGPRs and back with v_readfirstlane.
            valid = fx.max(fx.Int32(0), top - quarter * _TOKENS)
            base = b_base(info)
            payload = fx.Int64(page) * (PAGE * _ROW // 2) + fx.Int64(
                quarter * (_TOKENS * _ROW // 2)
            )
            scales = fx.Int64(page) * scale_page + fx.Int64(
                quarter * (_TOKENS * _SROW // 2)
            )
            for (near, far, stride), lead, plane, row, src in zip(
                fold_pairs,
                fold,
                (0, B_PLANE_KS),
                (_ROW, _SROW),
                (payload, scales),
            ):
                # The codes into padded planes (_QPLANE apart), the scales packed.
                copy = tdm_codes if row == _ROW else tdm
                second = _QPLANE if row == _ROW else _TOKENS * row
                if const_expr(lead == "-"):
                    for ptr, at in ((near, plane), (far, plane + second)):
                        copy(
                            _gptr(ptr, fx.BFloat16, 16),
                            src,
                            base + at,
                            (_TOKENS * row // 2,),
                            (1,),
                            (valid * (row // 2),),
                            8,
                            8,
                        )
                else:
                    copy(
                        _gptr(near, fx.BFloat16, 16),
                        src,
                        base + plane,
                        (2, _TOKENS * row // 2),
                        (stride, 1),
                        (None, valid * (row // 2)),
                        8,
                        8,
                    )

        def stage_b_head(first=False):
            """The DMAs of the B items the first B step stages ahead (``first``:
            item n_ai is known to exist)."""

            def stage_item(at):
                entry = lds_load(items_w + at * 8, fx.Int32, 2)
                stage_b(uniform(entry[0]), uniform(entry[1]))

            for ahead in range_constexpr(nb_b - 1):
                if const_expr(first and ahead == 0):
                    stage_item(n_ai)
                else:
                    if n_ai + ahead < n_items:
                        stage_item(n_ai + ahead)

        if const_expr(dbg != 3):
            for ahead in range_constexpr(nb_a - 1):
                # The ring's first pages that chunk 0 did not hold.
                if (a_early[0] <= ahead) & (n_a > ahead):
                    stage_a(fx.Int32(ahead))
            if n_a == 0:
                stage_b_head()

        # ---- queries: this wave's rows split into FP8 terms, kept in VGPRs ----
        q_resident = [_query_terms_v3(q_loaded[r], half) for r in range_constexpr(rpw)]
        selector = _selector_operand(lane16)
        initial = []
        for r in range_constexpr(rpw):
            initial.extend([fx.Float32(float("-inf")), fx.Float32(0.0)])
            initial.extend(
                [fx.Vector.filled(8, 0.0, fx.Float32) for _ in range_constexpr(8)]
            )

        def rebase(ref, l, acc, m):
            """Move the reference when a head's maximum passed it by
            2**REBASE_LOG2 (v2's ``rebase_log2`` rule). ``ref`` carries the
            reference minus P_SHIFT, so P = 2**(score - ref) needs no shift;
            ``l`` is this lane's part of the softmax sum (P's scale cancels in
            the epilogue): P over the lane's 16 tokens of each quarter, the
            head's other 16 being on ``lane ^ 16``. Both lanes take the same
            ``corr``, and the epilogue adds the two parts once, so no step
            pays the exchange and the add v2 makes for every quarter's sum
            (x1.009 on the M3.1 chunks, paired A/B). The sum rounds in another
            order than v2's, which moves output last bits only.
            With ``lane_max``, ``m`` is this lane's maximum, not the head's
            (see _head_max_v3), so the test needs no exchange: a head's two
            lanes (``lane ^ 16``) hold the same ``ref``, its maximum times
            ``unit`` is the larger lane's (``unit`` > 0: the product is
            monotone), and max(a, b) > c == (a > c) | (b > c), so the ballot
            is nonzero for the same quarters. The body, taken on ~2% of them, takes the
            head's maximum and its test, and moves the reference as before
            (bit for bit). The exchange left the path from the QK results to
            the ballot's branch, which every row quarter waits on: x1.010 on
            the M3.1 chunks, paired A/B (phase B's steps: x1.002 of it there,
            x1.008-1.011 on less correlated picks)."""
            grow = m > ref + fx.Float32(float(P_MAX_LOG2))
            moved = ballot(grow)
            if _rare(moved != fx.Int32(0)):
                ref, l, acc = move_ref(ref, l, acc, m, grow)
            return ref, l, acc

        def move_ref(ref, l, acc, m, grow):
            """``rebase``'s body: the reference moved and l and acc scaled."""
            if const_expr(lane_max):
                m = fx.Float32(fx.maxnumf(m, m.shuffle_xor(16, WAVE), fastmath="nnan"))
                grow = m > ref + fx.Float32(float(P_MAX_LOG2))
            new_ref = grow.select(m - fx.Float32(float(P_SHIFT)), ref)
            safe = (new_ref > fx.Float32(float("-inf"))).select(
                new_ref, fx.Float32(0.0)
            )
            corr = fx.Float32(fx.exp2(ref - safe, fastmath="afn"))
            acc = _rescale(acc, corr)
            l = l * corr
            return new_ref, l, acc

        def rebase_ahead(ref, l, acc, m, test, probs):
            """``rebase`` with its test made by the caller (``test``: the
            lane's grow and the wave's ballot of it) and P with its lane sum
            already computed from the reference before it (``probs``: P, the
            sum and ``redo``, which recomputes both from a moved reference):
            the body also recomputes P, so P need not wait for the test's
            branch (see run_rows). Returns (ref, l, acc, P, sum)."""
            grow, moved = test
            p, total, redo = probs
            if _rare(moved != fx.Int32(0)):
                ref, l, acc = move_ref(ref, l, acc, m, grow)
                p, total = redo(ref)
            return ref, l, acc, p, total

        def v_scale(b, lane_zero):
            """The selector's scale operand for dims block ``b`` (``lane_zero``
            keeps it in VGPRs)."""
            return fx.Int64(_E4M3_ONE << (8 * b)) | lane_zero

        def v_select(v_raw, b, sel_scale, place=None):
            """The selector WMMA of dims block ``b`` (V^T dims 16 b.. in F32)
            with scale operand ``sel_scale`` (``v_scale``); at tile_rows 8, in
            share_v (``place`` "share") and in phase B's single-row bodies
            ("single"), at one of two destinations (``_dq_dest``)."""
            a32 = fx.Vector.from_elements(
                [v_raw[0][0][e] for e in range_constexpr(8)]
                + [v_raw[1][0][e] for e in range_constexpr(8)],
                dtype=fx.Int32,
            )
            w = _wmma_scale16_32x16(a32, selector, v_raw[2], sel_scale)
            if const_expr(place in ("share", "single") and rpw == 2):
                w = _dq_dest(w, b)
            return w

        def v_tile(v_raw, b, lane_zero, place=None):
            """PV A operand of dims 16 b..: V^T dequantized by the selector WMMA
            (``v_select``). In phase B's single-row bodies ("single") at
            tile_rows 8 its FP16 result alternates between two staging buffers
            (``_dq_stage``).
            Phase B's paired body ("pair") keeps one destination (16 more
            VGPRs there spill) and alternates only the staging, its even
            blocks at _DQ_STAGE: the allocator converts the odd ones in place,
            into the destination, so WMMA b + 1 waited for block b's two PV
            WMMAs to read it; with an even block staged apart it issues right
            after the block's converts (B v_nop 41 -> 29, A walk renamed within
            its segments). The paired body is WMMA-bound (one selector and two
            PV WMMAs a block): x1.001 on the quick cases (paired A/B). Register
            placement only: bit-exact."""
            v = v_select(v_raw, b, v_scale(b, lane_zero), place).to(fx.Float16)
            if const_expr(place == "single" and rpw == 2):
                v = _dq_stage(v, b)
            if const_expr(place == "pair" and rpw == 2):
                v = _dq_stage(v, b, pinned=0)
            return v

        def tail_mask(raw, bound, quarter):
            """-inf past the row's in-page bound (its tail page: rare)."""
            lo = quarter * _TOKENS
            if _rare((bound < lo + _TOKENS) & (bound > lo)):
                raw = raw + _bound_mask(bound, quarter, half)
            return raw

        def v_private(p_v, p_vs):
            """V codes and scales of a quarter (the selector WMMA's operands)."""
            v_raw = [
                _rows_operand_v3(mem, p_v, p_vs, n, lane16, code_lane)
                for n in range_constexpr(2)
            ]
            v_raw.append(lds_load(p_vs + lane * _SROW, fx.Int64, 1)[0])
            return v_raw

        def v_shared(vq, b):
            """PV A operand of dims 16 b.. from the shared V quarter at ``vq``."""
            at = vq + b * 1024 + lane * 16
            lo, hi = lds_load(at, fx.Int32, 4), lds_load(at + 512, fx.Int32, 4)
            return fx.Vector.from_elements(
                [lo[e] for e in range_constexpr(4)]
                + [hi[e] for e in range_constexpr(4)],
                dtype=fx.Int32,
            ).bitcast(fx.Float16)

        def v_quarter(frame):
            """This wave's quarter of the V planes of the A page in the ring
            frame at LDS offset ``frame``."""
            return v_private(
                frame + A_PLANE_V + warp * _QPLANE,
                frame + A_PLANE_VS + warp * (_TOKENS * _SROW),
            )

        def share_v(frame, k, v_raw=None):
            """Dequantize quarter ``warp`` of the V of the A page in the ring
            frame at ``frame`` into the shared V (the operands ``v_tile`` gives
            each wave in the private walk).
            At tile_rows 8 the order is fixed: block b + 1's selector WMMA
            issues before block b's FP16 converts, and each group of
            _SHARE_GROUPS blocks is stored right after its last block's
            converts, while the next block's WMMA is in flight; the WMMA after
            that one issues after the stores. A store group waits for the WMMA
            in flight (thread trace: it issues once that WMMA has written its
            result). LLVM issued one group right behind a WMMA it had just
            issued, and the next block's converts after the stores, with no
            WMMA left in flight; here a group waits only for the rest of a
            WMMA issued 8 converts earlier, and the next block's converts
            co-execute under the WMMA issued after the stores. The scheduling
            barriers keep the WMMA ahead of the group's last converts and the
            next one behind its stores (without them LLVM restores its order).
            x1.001 on the quick cases (paired A/B); 3 + 3 + 2 the same, groups
            of 4 + 4 or 2 + 3 + 3 re-allocate the kernel (+160-180
            instructions). Instruction order only: bit-exact."""
            if const_expr(dbg == 1):
                # Debug: no attention math, the shared V included.
                return
            if const_expr(v_raw is None):
                v_raw = v_quarter(frame)
            lane_zero = fx.Int64((lane + k) >> 31)
            dst = lay["vbuf"] + warp * V_QUARTER + lane * 16

            def store(b, words):
                for j in range_constexpr(2):
                    lds_store(
                        dst + b * 1024 + j * 512,
                        fx.Vector.from_elements(
                            [words[j * 4 + e] for e in range_constexpr(4)],
                            dtype=fx.Int32,
                        ),
                        fx.Int32,
                    )

            if const_expr(rpw != 2):
                for b in range_constexpr(8):
                    store(b, v_tile(v_raw, b, lane_zero, "share").bitcast(fx.Int32))
                return
            # Each group's first block, by its end (one past its last block).
            firsts = {
                sum(_SHARE_GROUPS[: g + 1]): sum(_SHARE_GROUPS[:g])
                for g in range_constexpr(len(_SHARE_GROUPS))
            }
            ws = [v_select(v_raw, 0, v_scale(0, lane_zero), "share")]
            scale = v_scale(1, lane_zero)
            words = []
            for b in range_constexpr(8):
                if const_expr(b + 1 < 8):
                    ws.append(v_select(v_raw, b + 1, scale, "share"))
                    if const_expr(b + 2 < 8):
                        scale = v_scale(b + 2, lane_zero)
                    if const_expr(b + 1 in firsts):
                        # WMMA b + 1 stays ahead of block b's converts (no
                        # FlyDSL API places a single instruction; a full
                        # scheduling barrier does).
                        fx.rocdl.sched_barrier(0)
                words.append(ws[b].to(fx.Float16).bitcast(fx.Int32))
                if const_expr(b + 1 in firsts):
                    for i in range_constexpr(firsts[b + 1], b + 1):
                        store(i, words[i])
                    if const_expr(b + 1 < 8):
                        # WMMA b + 2 stays behind the group's stores.
                        fx.rocdl.sched_barrier(0)

        def pv_pair(vts, vq, ps, accs):
            """PV of a paired step from the shared V at ``vq`` (``vts``: its
            first V_AHEAD blocks): row 0 over the blocks in flight (while row
            1's P is computed), then row 1 over them, with blocks V_AHEAD..7
            read in one group after row 1's block PV_READ_AFTER, then both rows
            over those. LLVM ran row 0 first too, but issued the reads in two
            groups, each right behind a WMMA that last reads one of its
            destinations, and left one WMMA between block V_AHEAD's read and
            its first use.
            The WMMA / LDS-read sched groups pin this order: 2 to 6 WMMAs
            between a read and its first use (x1.009 on the M3.1 chunks,
            paired A/B; the group after row 1's block 3: x1.003; a read after
            each of row 1's blocks 0-2: 0.993). Each accumulator takes the same
            WMMAs in the same order: bit-exact."""
            for b in range_constexpr(V_AHEAD):
                accs[0][b] = _wmma_f16(vts[b], ps[0], accs[0][b])
            for b in range_constexpr(V_AHEAD):
                accs[1][b] = _wmma_f16(vts[b], ps[1], accs[1][b])
                if const_expr(b == PV_READ_AFTER):
                    for j in range_constexpr(V_AHEAD, 8):
                        vts.append(v_shared(vq, j))
            for b in range_constexpr(V_AHEAD, 8):
                for i in range_constexpr(2):
                    accs[i][b] = _wmma_f16(vts[b], ps[i], accs[i][b])
            # Groups fill in program order.
            fx.rocdl.sched_mfma(V_AHEAD + PV_READ_AFTER + 1)
            fx.rocdl.sched_dsrd(2 * (8 - V_AHEAD))
            fx.rocdl.sched_mfma(V_AHEAD - PV_READ_AFTER - 1)
            fx.rocdl.sched_mfma(2 * (8 - V_AHEAD))
            return accs

        def run_rows(rows_state, ts, at, word=None):
            """One quarter of rows ``ts`` (all selected it): v2's [QK, maxima] |
            per row a rare rebase branch | [V operand, P, PV]. rows_state: per
            row [ref, l, acc x 8]; ``at``: the quarter's operands and bounds,
            the item's word; its V source is ("private", p_v, p_vs, lane_zero)
            or ("lds", vq).
            A paired A step (the A walk's common step) computes P before its
            rebase tests' branches instead: [QK, maxima, tests, P from the
            reference before them] | per row a rare rebase branch that also
            recomputes the row's P | [PV]. Its exps no longer wait for the
            branches (x1.007 on the M3.1 chunks, paired A/B). Not on B's steps,
            whose exps co-issue with the V dequant's WMMAs after the branch
            (x0.991 with them), nor on A's single-row steps (x0.996 with
            them). Only FP16 P crosses a branch:
            ``_held`` keeps it converted, the rare body reads the quarter's K
            tiles again (its LDS slot holds them through the step), the first
            at an offset made through ``_tied`` (LLVM would reuse the step's
            K tile registers, live across the branches then) and the second
            after the first's QK (both at once spill), and redoes QK and
            ``_probs``, bit for bit. The exps take the reference through
            ``_tied`` after both tests' ballots, so the compares issue before
            them, not next to the branch (x1.005 of the x1.007).
            ``word`` (a paired A step's): the A walk's next item word, made
            uniform after the QK and returned after the rows (see run_item)."""
            k_tiles, v_src, bounds, quarter, _ = at
            pair = v_src[0] == "lds" and len(ts) == 2
            # Issued first: the LDS latency hides under QK.
            if const_expr(v_src[0] == "private"):
                v_raw = v_private(v_src[1], v_src[2])
            else:
                vts = [v_shared(v_src[1], b) for b in range_constexpr(V_AHEAD)]
            raws, maxes = [], []
            for t in ts:
                raw = tail_mask(_qk(q_resident[t], k_tiles), bounds[t], quarter)
                raws.append(raw)
                maxes.append(_head_max_v3(raw, unit, xor16=not lane_max))
            cur, refs_p, ps, totals = [], [], [], []
            if const_expr(word is not None):
                word = uniform(word)
            if const_expr(pair):
                tests = []
                for i in range_constexpr(len(ts)):
                    grow = maxes[i] > rows_state[i * 10] + fx.Float32(float(P_MAX_LOG2))
                    tests.append((grow, ballot(grow)))
                for i in range_constexpr(len(ts)):
                    ref = fx.Float32(
                        _tied(rows_state[i * 10], "v", [(t[1], "s") for t in tests])
                    )
                    # This lane's part of the row sum (see rebase).
                    p, total = _probs(raws[i], ref, unit, fx.Float16, exchange=False)
                    ps.append(_held(p))
                    totals.append(total)
                for i in range_constexpr(len(ts)):
                    ref, l = rows_state[i * 10], rows_state[i * 10 + 1]
                    acc = list(rows_state[i * 10 + 2 : i * 10 + 10])
                    ref, l, acc, ps[i], totals[i] = rebase_ahead(
                        ref,
                        l,
                        acc,
                        maxes[i],
                        tests[i],
                        (ps[i], totals[i], redo_probs(ts[i], at)),
                    )
                    cur.append([ref, l, acc])
            else:
                for i in range_constexpr(len(ts)):
                    ref, l = rows_state[i * 10], rows_state[i * 10 + 1]
                    acc = list(rows_state[i * 10 + 2 : i * 10 + 10])
                    ref, l, acc = rebase(ref, l, acc, maxes[i])
                    refs_p.append(ref)
                    cur.append([ref, l, acc])
                for i in range_constexpr(len(ts)):
                    # This lane's part of the row sum (see rebase).
                    p, total = _probs(
                        raws[i], refs_p[i], unit, fx.Float16, exchange=False
                    )
                    ps.append(p)
                    totals.append(total)
            accs = [cur[i][2] for i in range_constexpr(len(ts))]
            if const_expr(pair):
                accs = pv_pair(vts, v_src[1], ps, accs)
            for b in range_constexpr(0 if pair else 8):
                if const_expr(v_src[0] == "private"):
                    # A paired body keeps one destination (see _dq_dest).
                    place = "single" if len(ts) == 1 else "pair"
                    vt = v_tile(v_raw, b, v_src[3], place)
                else:
                    # Block b + V_AHEAD loads while block b's PV runs.
                    if const_expr(b + V_AHEAD < 8):
                        vts.append(v_shared(v_src[1], b + V_AHEAD))
                    vt = vts[b]
                for i in range_constexpr(len(ts)):
                    accs[i][b] = _wmma_f16(vt, ps[i], accs[i][b])
            res = []
            for i in range_constexpr(len(ts)):
                res.extend([cur[i][0], cur[i][1] + totals[i]])
                res.extend(accs[i])
            if const_expr(word is not None):
                res.append(word)
            return res

        def redo_probs(t, at):
            """P of row ``t`` on A item ``at``'s quarter from reference ``ref``
            (``rebase_ahead``'s ``redo``): its K tiles read from LDS again,
            QK, the tail mask, ``_probs`` (see run_rows)."""
            _, _, bounds, quarter, info = at

            def redo(ref):
                halves = []
                for n in range_constexpr(2):
                    if const_expr(n == 0):
                        word = fx.Int32(_tied(info, "s"))
                    else:
                        # The second tile's reads wait for the first's QK.
                        word = fx.Int32(_tied(info, "s", [(halves[7], "v")]))
                    rows_k = planes(word)
                    s = _qk_tile(
                        q_resident[t],
                        _rows_operand_v3(
                            mem, rows_k[0], rows_k[2], n, lane16, code_lane
                        ),
                    )
                    halves.extend([s[r] for r in range_constexpr(8)])
                raw = tail_mask(
                    fx.Vector.from_elements(halves, dtype=fx.Float32),
                    bounds[t],
                    quarter,
                )
                return _probs(raw, ref, unit, fx.Float16, exchange=False)

            return redo

        def run_item(grp, info, k, shared, k_tiles=None, word=None):
            """The rows of this wave that reach item (info)'s quarter
            (``k_tiles``: its K operand tiles if already read). With ``word``
            (the A walk's next item word, as loaded), the rows' state comes
            back with that word made uniform appended."""
            quarter = (info >> _Q_SHIFT) & (QUARTERS - 1)
            if const_expr(shared):
                p_k, p_v, p_ks, p_vs = planes(info)
            else:
                p_k, p_v, p_ks, p_vs = planes_b(info)
            bounds = [(info >> (8 * r)) & 0xFF for r in range_constexpr(rpw)]
            lo = quarter * _TOKENS
            if const_expr(k_tiles is None):
                k_tiles = [
                    _rows_operand_v3(mem, p_k, p_ks, n, lane16, code_lane)
                    for n in range_constexpr(2)
                ]
            if const_expr(shared):
                v_src = ("lds", lay["vbuf"] + quarter * V_QUARTER)
            else:
                # VGPR block scales of the selector (see pa_sparse_prefill_nvfp4_v2).
                v_src = ("private", p_v, p_vs, fx.Int64((lane + k) >> 31))
            at = (k_tiles, v_src, bounds, quarter, info)
            if const_expr(dbg == 1):
                # Debug: the walk and its DMA only (no attention math).
                pass
            elif const_expr(rpw == 2):
                # One body a step: both rows, row 0 alone or row 1 alone (an A
                # page's barrier item can have neither). Phase A's pages are
                # shared, so both rows usually reach the quarter; phase B's are
                # one row's, so one row usually does. The hints let block
                # placement keep the common body on the step's fall-through
                # path and lay the uncommon one out of line: in A both
                # single-row bodies, under one rare "not both rows" test made
                # after the paired ``if`` (see _expect), in B the paired body
                # (row 1's body ends at the B loop's latch, so the common path
                # passes it on the back edge either way). Each test is one
                # integer compare: both rows, min(b0, b1) > lo; one row, b0 >
                # lo >= b1 as a sign test (the bounds and lo are 0..255, no
                # overflow). An ``&`` of two compares lowers through lane
                # masks (s_cselect, s_and with exec, a vcc branch): up to 8
                # dependent SALU ops ahead of each of the step's branches.
                b0, b1 = bounds[0], bounds[1]
                if const_expr(word is not None):
                    # The next item word made uniform in this step's body (see
                    # the A walk): in the paired body after its QK, in the
                    # rare other body from a second read of it issued at that
                    # body's start (paired A/B on the quick cases: x1.005,
                    # x0.999 with the read at its end; the latency hides
                    # under the single-row body). Reading the word
                    # loaded at the step's top there instead keeps that VGPR
                    # live through the paired body, and the tq8 build spills
                    # (2-6 VGPRs in every placement tried). The two tests are
                    # complements, so one of them sets ``nw``.
                    nw = fx.Int32(0)
                    if _expect(fx.min(b0, b1) > lo, shared):
                        out = run_rows(grp, (0, 1), at, word)
                        grp = out[:20]
                        nw = out[20]
                    if _rare(fx.min(b0, b1) <= lo):
                        # An offset LLVM cannot merge with the step's read.
                        again = item_info(fx.Int32(_tied(k, "s")) + 1)
                        if ((b0 - lo - 1) | (lo - b1)) >= 0:
                            grp = run_rows(grp[:10], (0,), at) + grp[10:]
                        if ((b1 - lo - 1) | (lo - b0)) >= 0:
                            grp = grp[:10] + run_rows(grp[10:], (1,), at)
                        nw = uniform(again)
                    grp = grp + [nw]
                else:
                    if _expect(fx.min(b0, b1) > lo, shared):
                        grp = run_rows(grp, (0, 1), at)
                if const_expr(word is not None):
                    pass
                elif const_expr(shared):
                    # The common path passes one branch after the paired body,
                    # not two (x1.020 on the M3.1 chunks, paired A/B).
                    if _rare(fx.min(b0, b1) <= lo):
                        if ((b0 - lo - 1) | (lo - b1)) >= 0:
                            grp = run_rows(grp[:10], (0,), at) + grp[10:]
                        if ((b1 - lo - 1) | (lo - b0)) >= 0:
                            grp = grp[:10] + run_rows(grp[10:], (1,), at)
                else:
                    if ((b0 - lo - 1) | (lo - b1)) >= 0:
                        grp = run_rows(grp[:10], (0,), at) + grp[10:]
                    if ((b1 - lo - 1) | (lo - b0)) >= 0:
                        grp = grp[:10] + run_rows(grp[10:], (1,), at)
            else:
                if bounds[0] > lo:
                    grp = run_rows(grp, (0,), at)
            return grp

        # ---- the walk: this wave's A items (CTA ring), then its B items ----
        # The walk's LDS reads of its own metadata are issued a step ahead: the
        # next item's word (in the A walk carried as loaded and made uniform at
        # the start of its step), an A page's ring entry and its V planes
        # before the page's barrier, a B item's staging (page, word) an item
        # early. Read when needed, each one's LDS latency stalled the
        # wave in every step (and the A page's lockstep path).
        ng = len(initial)

        def item_info(i):
            return lds_load(items_w + i * 8 + 4, fx.Int32, 1)[0]

        def plane_barrier():
            """CTA barrier that publishes the planes the waves' tensor DMAs
            wrote (each wave waited for its own first) without a fence:
            gpu.barrier() signals after a workgroup fence, s_wait_dscnt 0 (and
            loadcnt / storecnt 0), which would drain the LDS loads a step
            issues ahead of it. FlyDSL has no fence-free barrier, hence the raw
            ROCDL split barrier (x1.006 on the M3.1 chunks at the A page's
            barrier, paired A/B); the wavefront-scope fences emit no code and
            only keep LDS accesses on their side of it."""
            fx.memory_fence(syncscope="wavefront", ordering=fx.AtomicOrdering.Release)
            fx.rocdl.s_barrier_signal(-1)
            fx.rocdl.s_barrier_wait(-1)
            fx.memory_fence(syncscope="wavefront", ordering=fx.AtomicOrdering.Acquire)

        def publish_first():
            """Page 0's planes published before the walk (page idx + 1's at
            page idx's first barrier)."""
            if n_a > 0:
                if n_a > 1:
                    tdm_ops.tensor_wait(1)
                else:
                    tdm_ops.tensor_wait(0)
                gpu.barrier()

        a_init = list(initial) + [item_info(fx.Int32(0))]
        if const_expr(early_v and dbg != 3):
            publish_first()
        # Outside the walk's loops and branches: an s_setprio in a step would
        # sit on the lockstep path.
        fx.rocdl.s_setprio(PRIO_A)
        if const_expr(word_in_body):
            # Here, not at the load: there the read's wait and readfirstlane
            # re-allocate the prologue (the tq8 build spills 3 VGPRs more).
            a_init[ng] = uniform(a_init[ng])

        for k_i, state in range(fx.Int32(0), n_ai, fx.Int32(1), init=a_init):
            k = fx.Int32(k_i)
            st = list(state)
            # A SALU op waits for the VALU SGPR writes issued before it, so
            # the item word's readfirstlane held up the loop counter and exit
            # test as the previous step's yield (17 cycles a step), and the
            # word's decode, which the step's K reads wait for, at the step's
            # top (19 cycles a step, ATT). On two rows a wave the previous
            # step's body makes it uniform instead, where no SALU op follows
            # it for a while (see run_item): x1.008 on the M3.1 chunks,
            # paired A/B.
            if const_expr(word_in_body):
                info = st[ng]
            else:
                info = uniform(st[ng])
            nxt = item_info(k + 1)
            # With early V the item's K tiles are published (a page head's at
            # the previous page's first barrier), so a head step's reads land
            # under the page's barriers instead of after them, where every
            # wave of the CTA issued its K and V reads at once (x1.010 on the
            # M3.1 chunks, paired A/B; read in the head body after barrier 1,
            # the value joined with the other steps' reads: x1.004).
            k_tiles = None
            if const_expr(early_v):
                rows_k = planes(info)
                k_tiles = [
                    _rows_operand_v3(mem, rows_k[0], rows_k[2], n, lane16, code_lane)
                    for n in range_constexpr(2)
                ]
            # The page head (barriers, ring staging, the shared V) runs on
            # about one step in four; hinted rare all the same, so its code
            # sits out of line and the other steps fall through into their
            # item instead of jumping over it (the head steps wait at its
            # barriers anyway).
            if _rare(((info >> _HEAD_SHIFT) & 1) != 0):
                # The A walk carries the item word as a raw i32 (see run_item):
                # typed here, so the selects below can take Python ints.
                idx = fx.Int32((info >> _IDX_SHIFT) & 0x7F)
                # Page idx's ring frame, off the item word as in ``planes``.
                frame = ((info >> _FRAME_SHIFT) & 7) * A_SLOT
                a_entry = lds_load(lay["alist"] + (idx + (nb_a - 1)) * 8, fx.Int32, 2)
                v_early = None
                if const_expr(early_v):
                    v_early = v_quarter(frame)
                if const_expr(dbg != 3):
                    # Page idx + nb_a - 1's DMA (its frame nb_a - 1 frames on)
                    # is built here and only issued after the barrier, which
                    # frees that frame: the ring entry's uniform reads and the
                    # descriptor's fields land between the barrier's signal
                    # and wait (only the page address's 64-bit multiply chain
                    # follows the wait), not after it, where every wave of
                    # the CTA ran them in lockstep before the shared V. Past
                    # the A list's end it is a NULL tensor (count 0): with a
                    # branch around the DMA, LLVM sinks the whole descriptor
                    # into the branch, after the barrier.
                    ahead = frame + (nb_a - 1) * A_SLOT
                    ahead = (ahead >= nb_a * A_SLOT).select(
                        ahead - nb_a * A_SLOT, ahead
                    )
                    a_next = a_desc(
                        uniform(a_entry[0]),
                        uniform(a_entry[1]),
                        ahead,
                        (idx + (nb_a - 1) < n_a).select(_TDM_VALID, 0),
                    )
                # Page idx: this wave's plane landed (only later A pages' DMAs
                # may be in flight; B's start after the last wait), the barrier
                # publishes every plane and frees page idx - 1's slot (and the
                # shared V). With early V every wave also waits for page
                # idx + 1's plane, which the barrier publishes.
                # No fence: the LDS loads in flight at it are this step's item
                # word, K tiles, ring entry and page idx's V quarter (slot idx,
                # not the slot page idx + 2's DMA overwrites); every read of
                # page idx - 1 or the shared V that feeds the math completed at
                # its WMMA, and the second barrier drained the rest.
                if const_expr(dbg != 3):
                    tdm_ops.tensor_wait(0)
                plane_barrier()
                if const_expr(dbg != 3):
                    tdm_ops.tensor_load_2d(a_next)
                    # The B rings' first items, after the last A page's
                    # barrier (once a CTA: rare). "Page idx is the last and
                    # this wave has B items" as one sign test (n_a - 2 - idx
                    # is -1 on the last page, >= 0 before it): the two
                    # compares ``&``-ed lowered through lane masks, 8
                    # dependent SALU ops after the barrier, and the body was
                    # laid out inline, a taken branch on every page head.
                    last_a = (n_a - 2) - idx
                    if _rare((last_a & (n_ai - n_items)) < 0):
                        stage_b_head(first=True)
                if ((info >> _DQ_SHIFT) & 1) != 0:
                    share_v(frame, k, v_early)
                # Publishes page idx's V quarters.
                gpu.barrier()
            if const_expr(word_in_body):
                grp_a = run_item(st[:ng], info, k, True, k_tiles, nxt)
            else:
                grp_a = run_item(st[:ng], info, k, True, k_tiles) + [nxt]
            final_a = yield grp_a

        # Item n_ai's word came with the A walk; then (page, word) of the items
        # the first B step stages ahead.
        b_init = list(final_a[:ng]) + [uniform(final_a[ng])]
        fx.rocdl.s_setprio(PRIO_B)
        for j in range_constexpr(1, nb_b):
            e = lds_load(items_w + (n_ai + j) * 8, fx.Int32, 2)
            b_init.extend([uniform(e[0]), uniform(e[1])])
        for k_i, state in range(n_ai, n_items, fx.Int32(1), init=b_init):
            k = fx.Int32(k_i)
            st = list(state)
            # Carried: item k's word, then (page, word) of items k + 1 ..
            # k + nb_b - 1; item k + nb_b is read for the next step.
            info = st[ng]
            queue = st[ng + 1 :]
            nxt = lds_load(items_w + (k + nb_b) * 8, fx.Int32, 2)
            if const_expr(dbg != 3):
                # Item k is done when at most the later in-flight item's DMAs
                # (one a folded pair, two an unfolded one) remain.
                if const_expr(nb_b == 3):
                    if k + 1 < n_items:
                        tdm_ops.tensor_wait(b_dmas)
                    else:
                        tdm_ops.tensor_wait(0)
                else:
                    tdm_ops.tensor_wait(0)
                if k + (nb_b - 1) < n_items:
                    stage_b(queue[-2], queue[-1])
            grp_b = run_item(st[:ng], info, k, False)
            final = yield (
                grp_b + queue[1:2] + queue[2:] + [uniform(nxt[0]), uniform(nxt[1])]
            )

        # ---- epilogue: one owner a row, no merge ----
        tdm_ops.tensor_wait(0)
        out_bf16 = fx.recast_iter(fx.BFloat16, output)
        # The lane's id and its offset in a row, with the lane counted again
        # here over the exec mask (the whole wave: every branch that masks
        # lanes closed in the prologue). Raw ROCDL, as neither stable lane id
        # works: the query loads' lane16 * sq_head, reused here, stays live
        # through the walk and spills (a scratch reload the stores wait for;
        # the pending scratch store also drops the early VGPR release at the
        # end), and a lane id from thread_id or fx.gpu.lane_id
        # (mbcnt_lo(-1, 0)) is the workitem-id VGPR, which then stays live
        # through the walk and shifts its allocation (spill-free this way:
        # x1.0035 on the M3.1 chunks, paired A/B). The MXFP8 stores take the
        # same lane id.
        lane_e = below(ballot(fx.Boolean(True)))
        lane_off = (lane_e & 15) * sq_head + half * 8
        if const_expr(quant_mx):
            groups = MxFp8Groups(quantized_output, output_scale)
            mx_off = (lane_e & 15) * HEAD_DIM + half * 8

        def mx_row(seq, inv, acc):
            """Row ``seq`` as MXFP8: group g of head ``lane & 15`` is dims
            blocks 2g and 2g + 1, 8 dims each on this lane and on ``lane ^ 16``."""
            for g in range_constexpr(HEAD_DIM // 32):
                values, offsets = [], []
                for b in range_constexpr(2 * g, 2 * g + 2):
                    values.append(
                        (
                            acc[b]
                            * fx.Vector.from_elements(
                                [inv], dtype=fx.Float32
                            ).broadcast_to(8)
                        ).to(fx.BFloat16)
                    )
                    offsets.append(fx.Int64(seq) * (GROUP * HEAD_DIM) + mx_off + b * 16)
                groups.store(values, offsets, (16,), WAVE)

        def pad_row(seq):
            """Padded bucket row ``seq`` (one wave): FP8 zeros, unit scales."""
            codes = fx.add_offset(
                fx.recast_iter(fx.Int8, quantized_output),
                fx.Int64(seq) * (GROUP * HEAD_DIM) + lane_e * 16,
            )
            for j in range_constexpr(GROUP * HEAD_DIM // (WAVE * 16)):
                fx.ptr_store(
                    fx.Vector.filled(4, 0, fx.Int32),
                    fx.recast_iter(
                        fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 4),
                        fx.add_offset(codes, j * WAVE * 16),
                    ),
                )
            sc = fx.recast_iter(fx.Int8, output_scale)
            for j in range_constexpr(GROUP * HEAD_DIM // 32 // WAVE):
                sc[fx.Int64(seq) * (GROUP * HEAD_DIM // 32) + j * WAVE + lane_e] = (
                    fx.Int32(E8M0_ONE).to(fx.Int8)
                )

        for r in range_constexpr(rpw):
            row = tile * tq + my_rows[r]
            # The row's sum: this lane's part and its head's other lane's.
            l_sum = final[r * 10 + 1]
            l_sum = l_sum + l_sum.shuffle_xor(16, WAVE)
            # A row without a visible key keeps O = 0: store zeros.
            inv = fx.Float32(rcp_f32((l_sum > 0.0).select(l_sum, fx.Float32(1.0))))
            if const_expr(quant_mx):
                if row < rows:
                    mx_row(row * kv_heads + kvh, inv, final[r * 10 + 2 : r * 10 + 10])
                elif row < quant_rows:
                    pad_row(row * kv_heads + kvh)
            elif row < rows:
                seq = row * kv_heads + kvh
                for b in range_constexpr(8):
                    value_out = (
                        final[r * 10 + 2 + b]
                        * fx.Vector.from_elements([inv], dtype=fx.Float32).broadcast_to(
                            8
                        )
                    ).to(fx.BFloat16)
                    fx.ptr_store(
                        value_out,
                        fx.add_offset(
                            out_bf16, fx.Int64(seq) * sq_row + lane_off + b * 16
                        ),
                    )

    @flyc.jit
    def launch(
        query: fx.Pointer,
        key: fx.Pointer,
        value: fx.Pointer,
        ks: fx.Pointer,
        vs: fx.Pointer,
        table: fx.Pointer,
        context: fx.Pointer,
        output: fx.Pointer,
        rows: fx.Int32,
        kv_heads: fx.Int32,
        table_stride: fx.Int32,
        sk_block: fx.Int32,
        sq_row: fx.Int32,
        sq_head: fx.Int32,
        pages: fx.Int32,
        quantized_output: fx.Pointer,
        output_scale: fx.Pointer,
        quant_rows: fx.Int32,
        stream: fx.Stream,
    ):
        # The MXFP8 output's padded bucket rows past ``rows`` get CTAs too.
        grid_rows = rows
        if const_expr(quant_mx):
            grid_rows = fx.max(rows, quant_rows)
        kernel(
            query,
            key,
            value,
            ks,
            vs,
            table,
            context,
            output,
            rows,
            kv_heads,
            table_stride,
            sk_block,
            sq_row,
            sq_head,
            pages,
            quantized_output,
            output_scale,
            quant_rows,
            value_attrs=(
                {"rocdl.waves_per_eu": int(waves_per_eu)} if waves_per_eu else None
            ),
        ).launch(
            grid=((grid_rows + tq - 1) // tq, kv_heads, 1),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    compiled = {"launch": launch, "kernel": kernel, "lds": lay}
    _CACHE[key] = compiled
    return compiled
