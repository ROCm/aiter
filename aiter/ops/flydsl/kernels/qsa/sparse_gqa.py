# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL QSA sparse paged GQA.

One workgroup owns ``(row, kv_head, split)``.  Q is staged once, paged K/V
are gathered in ``BLOCK_N`` tiles, QK and PV use BF16 MFMA, and online
softmax is maintained in log2 space.  Decode runs BLOCK_N=16 over two waves
with split-K; prefill runs BLOCK_N=32 over two waves and, once the grid
alone fills the machine, writes its output directly.

gfx942 aliases K and V in one LDS tile so the tile stays under 64 KiB.
gfx950 decode still overlays one tile. Only gfx950 prefill stores K and V
separately (``split_kv_lds``) and gathers this tile's V after K is
visible so QK can run while V is in flight.  Softmax stays in registers
(full-D QK on every wave, in-wave P transpose); LDS is MMA scratch, which
decode also uses once to share a workgroup's single Q load across waves.
Expand, partial RoPE, and the sigmoid output gate remain outside paged GQA.

The GQA shape is a build parameter: the caller's tensors supply it.
Host dispatch lives in ``aiter.ops.flydsl.qsa_paged``.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.compiler.protocol import dsl_size_of
from flydsl.expr import (
    BFloat16,
    Float32,
    Int32,
    Int64,
    const_expr,
    fastmath,
    gpu,
    range_constexpr,
)
from flydsl.expr import math as fxmath

from aiter.jit.utils.chip_info import get_lds_capacity_bytes
from aiter.ops.flydsl.kernels.kernels_common import (
    LOG2E,
    ceildiv,
    div_nonneg,
    kernel_signature,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    AITER_FLYDSL_KERNARG_PRELOAD,
    AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
    buf_base_i64,
    buf_copy_atom,
)

# BN32 prefill workgroups per CU. Unlike the decode bands below, this does
# not move with head_dim: halving D halves the LDS tile, so residency alone
# predicts eight, but 8 per CU measured slower than 4 at D=128 on every M
# from 16 to 512. Whatever sets this number, it is not the LDS footprint,
# and it is the same number at both head widths. The launch multiplies it
# by the device CU count, so 256 CUs on gfx950 still targets 1024 workgroups.
_PREFILL_WGS_PER_CU = 4
# Decode workgroup width. The BN16 LDS maps are expressed per (token, D-chunk)
# rather than per lane, so this is free to move between 128 and 256. BN16 is a
# single subtile, so qk_split never engages and every wave recomputes the whole
# QK; halving the waves halves that duplication. It costs 42 VGPRs of extra PV
# accumulator per wave and still wins by 1-12%, more as L and M grow. 128 also
# held at D=128, so like BN16 it needs no head_dim term.
_DECODE_THREADS = 128
# Splits for the batches where the grid alone cannot fill the machine: 64
# leaves half the SIMDs of half the CUs idle and costs ~12% in the split
# kernel. Past the band ceiling below, doubling splits only buys a bigger
# merge.
_TINY_SPLITS = 128
# Decode band ceilings on ``base_programs``, as (128-split, 64-split,
# 32-split, 16-split BN16), for a narrow (D <= 128) and a wide (D > 128) KV
# head. Past the last ceiling the launch falls to the BN32 prefill tile. A
# narrower head is less work per program, so the grid needs more programs
# before it covers the machine and every ceiling moves out. Fitted on gfx950
# over D in {128, 256} crossed with 10 and 24 query heads, five repeats per
# point: the crossovers track head_dim and not the query count. Each ladder
# is exact for its own D and within ~1% on the other shapes, where the two
# split counts measured tied. Note the 64-split ceilings are 12 and 16, not 12
# and 24 -- the doubling is the direction, not the law. This ladder is the
# gfx950 fit. gfx942 uses it unchanged until a sweep on that arch moves the
# ceilings.
#
# The last two ceilings were refit after decode started gathering K/V a tile
# ahead, which made a BN16 tile cheap enough to beat BN32 at larger grids.
# Both best grids sit near 512 to 1024 workgroups. A narrow head keeps BN16
# up to 96 base programs (BN16/16 splits beat the BN32 prefill split by 5 to
# 15% from 48 up, and BN16/32 by 6 to 8% at 36 and 40). A wide head has one
# BN16/16-split rung, at 25 to 32 programs, where it beat BN32/32 by 3 to 7%
# on four measurements; at 36 to 64 programs BN32 is level or ahead, so the
# rung stops there.
_NARROW_HEAD_DIM = 128
_DECODE_BANDS_NARROW = (4, 16, 40, 96)
_DECODE_BANDS_WIDE = (2, 12, 24, 32)
# Empty running max, masked score, and empty-split LSE. fastmath "fast"
# includes ninf, so a compare against this value is emitted with fastmath
# none and the max itself is tagged nnan only. A fully masked row keeps
# the max here and exponentiates against 0.
_NEG_INF = float("-inf")


def _ds_write2st64_b64(addr, data0, data1, offset0=0, offset1=16):
    """Store two BF16x4 vectors with one gfx950 ``ds_write2st64_b64``.

    Offsets are st64 units (512 B). Pinned FlyDSL has no atom for this
    paired LDS write, so the instruction and its memory clobber stay raw.
    Two scalar ``ds_store_b64`` would split the one base register this V
    layout addresses.
    """
    off = f"offset0:{offset0} offset1:{offset1}"
    if offset0 == 0:
        off = f"offset1:{offset1}"
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [addr.ir_value(), data0.ir_value(), data1.ir_value()],
        f"ds_write2st64_b64 $0, $1, $2 {off}\n",
        "v,v,v,~{memory}",
        has_side_effects=True,
    )


def _launch_config(
    rows: int, n_sel: int, n_kv_heads: int, head_dim: int, num_cus: int
) -> tuple[int, int, int]:
    """Return ``(BLOCK_N, threads, splits)`` using the tuned policy.

    ``num_cus`` sizes the prefill split target. The decode ladder does not
    read it. Callers pass the count; this does not query the device.
    """
    if num_cus < 1:
        raise ValueError(f"num_cus must be positive, got {num_cus}")
    base_programs = rows * n_kv_heads
    # Split bands follow head width: D<=128 uses (4, 16, 40, 96), and wider D
    # uses (2, 12, 24, 32). The launch takes BN16 with 128 splits, then 64,
    # then 32, then 16, as ``base_programs`` crosses those ceilings.
    tiny_max, mid_max, split32_max, bn16_max = (
        _DECODE_BANDS_NARROW if head_dim <= _NARROW_HEAD_DIM else _DECODE_BANDS_WIDE
    )
    if base_programs <= tiny_max:
        block_n, target_splits, threads = 16, _TINY_SPLITS, _DECODE_THREADS
    elif base_programs <= mid_max:
        block_n, target_splits, threads = 16, 64, _DECODE_THREADS
    elif base_programs <= split32_max:
        block_n, target_splits, threads = 16, 32, _DECODE_THREADS
    elif base_programs <= bn16_max:
        block_n, target_splits, threads = 16, 16, _DECODE_THREADS
    # Prefill runs BN32. Halving the tile halves the
    # live gather and QK state, which drops the kernel from 204 to 122 VGPRs
    # and all but removes its instruction-issue stalls. Occupancy is not the
    # reason: the grid is unchanged, so the extra residency headroom BN32
    # unlocks goes unused at these shapes.
    #
    # Split so the grid lands on four workgroups per CU. Past that point
    # splitting buys no extra parallelism and still pays merge and
    # address-chase duplication. See ``_PREFILL_WGS_PER_CU``: four is
    # measured, and it is not the LDS residency limit it was once read as.
    else:
        block_n, threads = 32, 128
        target_splits = max(1, (_PREFILL_WGS_PER_CU * num_cus) // base_programs)

    tiles = max(1, ceildiv(n_sel, block_n))
    max_useful_splits = 1 << (tiles.bit_length() - 1)
    return block_n, threads, min(max_useful_splits, target_splits)


def _merge_slice(head_dim: int) -> int:
    """D elements one merge workgroup owns.

    The merge is one wave per (row, head, D slice), one element per lane, so
    the grid scales with D instead of leaving most CUs idle at small batches.
    Each lane walks every split for its element; ``n_splits`` is at most 128.
    """
    return 64 if head_dim % 64 == 0 else 32


def _paged_gqa_coverage_reason(
    head_dim: int,
    block_n: int,
    block_threads: int,
) -> str | None:
    """Why this launch drops a tail of D, or None when every dimension is covered.

    The gather issues eight-element chunks, ``block_threads // block_n`` of
    them per round, and integer division drops a short round (D=32 has no
    round and the builder's ``next`` raises; D=96 gathers 64). The K image
    splits those rounds by a quarter radix of at most 4, so a remainder
    aliases. The PV tile makes D a multiple of 32, which ``_merge_slice``
    always divides, so the merge has no tail of its own.
    """
    col_owners = block_threads // block_n
    d_chunks = head_dim // 8
    if col_owners < 1 or d_chunks < col_owners or d_chunks % col_owners:
        return f"head_dim {head_dim} does not fill the {block_n}x{block_threads} gather"
    gather_rounds = d_chunks // col_owners
    quarter = min(4, gather_rounds)
    if gather_rounds % quarter:
        return f"head_dim {head_dim} does not fill the K LDS map"
    num_waves = block_threads // 64
    if num_waves < 1 or head_dim % (num_waves * 16):
        return f"head_dim {head_dim} does not fill the PV tile"
    return None


def _token_major_gather(split_kv_lds: bool, block_n: int, block_threads: int) -> bool:
    """Whether the K/V gather maps consecutive lanes to the same token row.

    A token-major gather lets neighbouring lanes issue contiguous vector
    loads, which is cheaper than the column-major mapping. It is only used
    with the split K/V LDS layout and when the tile shape allows it.
    """
    tokens_per_wave = 64 * block_n // block_threads
    return split_kv_lds and tokens_per_wave % 16 == 0


def _paged_gqa_lds_bytes(
    head_dim: int, block_n: int, block_threads: int, use_k32: bool
) -> int:
    """Bytes of the split kernel's ``SharedStorage``, including tail alignment.

    The fields are KV, the score tile, one partial per wave and, with the
    token-major gather, one live mask per wave. gfx950
    prefill keeps K and V in separate regions; gfx942 and gfx950 decode
    overlay them, and gfx942 pads each K row by 8. ``dsl_size_of`` rounds
    the struct up to 16. The compiler's ``group_segment`` size leaves that
    tail off (165896 where this reports 165904) and both device limits are
    multiples of 16, so the two sizes reject the same shapes.
    """
    num_waves = block_threads // 64
    n_subtiles = block_n // 16
    # Same predicates as the storage struct below.
    token_major_v = use_k32 and block_n == 16
    split_kv_lds = use_k32 and not token_major_v
    qk_split = not token_major_v and num_waves > 1 and n_subtiles % num_waves == 0
    qk_score_slots = n_subtiles * 64 * 4 if qk_split else 1
    token_major_gather = _token_major_gather(split_kv_lds, block_n, block_threads)
    if use_k32:
        kv_elems = block_n * head_dim * (2 if split_kv_lds else 1)
    else:
        kv_elems = block_n * (head_dim + 8)
    # (byte size, alignment) in declaration order. Array[T, n, align].
    fields = (
        (kv_elems * 2, 16),
        (qk_score_slots * 4, 16),
        (num_waves * 4, 4),
    )
    if token_major_gather:
        fields += ((num_waves * 8, 8),)
    offset = 0
    align = 1
    for size, field_align in fields:
        offset = ceildiv(offset, field_align) * field_align
        offset += size
        align = max(align, field_align)
    return ceildiv(offset, align) * align


def _paged_gqa_lds_reason(lds_bytes: int, use_k32: bool) -> str | None:
    """Why this split tile does not fit in LDS, or None when it does.

    ``use_k32`` is the gfx950 layout. The overlay layout is gfx942, whose
    workgroup LDS is 64 KiB.
    """
    arch = "gfx950" if use_k32 else "gfx942"
    capacity = get_lds_capacity_bytes(arch)
    if lds_bytes > capacity:
        return f"shared memory {lds_bytes} exceeds {arch} LDS capacity {capacity}"
    return None


def _build_merge_kernel(n_splits: int, head_dim: int):
    """The split-merge kernel: one wave per ``(row, head, D slice)``."""
    # The merge reduces LSE in one wave, so a lane owns this many splits.
    merge_per_lane = (n_splits + 63) // 64
    merge_slots = merge_per_lane * 64
    merge_slice = _merge_slice(head_dim)

    @fx.struct
    class MergeStorage:
        weights: fx.Array[Float32, merge_slots, 16]

    @flyc.kernel(
        name="qsa_sparse_gqa_merge_"
        + kernel_signature(ns=n_splits, ds=merge_slice, d=head_dim),
        known_block_size=[64, 1, 1],
    )
    def merge_kernel(
        partial_out: fx.Tensor,
        partial_lse: fx.Tensor,
        out: fx.Tensor,
    ):
        row = fx.block_idx.x
        head = fx.block_idx.y
        d_slice = fx.block_idx.z
        lane = fx.thread_idx.x
        zero_f = Float32(0.0)
        neg_inf = Float32(_NEG_INF)
        # The wave reduces the LSEs, so past 64 splits a lane owns several.
        # An empty split is -inf and must lose to any finite LSE.
        lses = []
        for j in range_constexpr(merge_per_lane):
            s = lane + Int32(j * 64)
            s_live = s < Int32(n_splits)
            part_lse = partial_lse[s_live.select(s, Int32(0)), row, head]
            lses.append(s_live.select(part_lse, neg_inf))

        # The partial outputs do not depend on the weights, so issue them
        # behind the LSE loads. The reduce, the weight stores and the barrier
        # then run while they are in flight, and the LSE wait does not cover
        # them because the loads complete in order. A lane past the slice
        # reads lane 0's element; only lanes in the slice write.
        in_slice = lane < Int32(merge_slice)
        d = d_slice * Int32(merge_slice) + in_slice.select(lane, Int32(0))
        parts = []
        for s in range_constexpr(n_splits):
            parts.append(Float32(partial_out[Int32(s), row, head, d]))

        lse_max = lses[0]
        for j in range_constexpr(merge_per_lane):
            if const_expr(j > 0):
                lse_max = fx.max(lse_max, lses[j], fastmath="nnan")
        for sh in (32, 16, 8, 4, 2, 1):
            lse_max = fx.max(
                lse_max, fx.gpu.shuffle_xor(lse_max, sh, 64), fastmath="nnan"
            )

        merge_storage = fx.SharedAllocator().allocate(MergeStorage).peek()
        weights = merge_storage.weights.view(fx.make_layout(merge_slots, 1))

        with fastmath(None):
            any_live = lse_max > neg_inf
        lse_exp = any_live.select(lse_max, zero_f)
        den = zero_f
        for j in range_constexpr(merge_per_lane):
            with fastmath(None):
                split_live = lses[j] > neg_inf
            lse_exp_j = split_live.select(lses[j], lse_exp)
            w = split_live.select(fxmath.exp2(lse_exp_j - lse_exp), zero_f)
            weights[lane + Int32(j * 64)] = w
            den = den + w
        for sh in (32, 16, 8, 4, 2, 1):
            den = den + fx.gpu.shuffle_xor(den, sh, 64)
        gpu.barrier()

        if in_slice:
            merged = zero_f
            for s in range_constexpr(n_splits):
                merged = merged + weights[Int32(s)] * parts[s]
            value = (den > zero_f).select(merged / den, zero_f)
            out[row, head, d] = value.to(BFloat16)

    return merge_kernel


def build_qsa_sparse_gqa_module(
    n_q_heads: int,
    n_kv_heads: int,
    head_dim: int,
    page_size: int,
    use_k32: bool,
    block_n: int,
    block_threads: int,
    n_splits: int,
    wide_cache: bool,
    kv_strides: tuple[int, int, int] | None = None,
):
    if n_kv_heads < 1 or n_q_heads % n_kv_heads:
        raise ValueError(
            f"{n_q_heads} query heads do not group over {n_kv_heads} KV heads"
        )
    group_size = n_q_heads // n_kv_heads
    dense_kv_strides = (
        page_size * n_kv_heads * head_dim,
        n_kv_heads * head_dim,
        head_dim,
    )
    if kv_strides is None:
        kv_strides = dense_kv_strides
    # The page/token/head strides only reach the kernel as constants on the
    # wide path; the narrow descriptor reads them from the runtime layout.
    strided_wide = wide_cache and tuple(kv_strides) != dense_kv_strides
    # The group occupies the M dim of one 16x16 MFMA, and D is walked in
    # K32 steps of eight-element vectors.
    if group_size > 16:
        raise ValueError(f"group must fit one MFMA M dim, got {group_size}")
    if head_dim % 32:
        raise ValueError(f"head_dim must be a multiple of 32, got {head_dim}")
    # Pad K (and aliased KV) rows so consecutive columns do not share LDS
    # banks on 128-bit stores; a bare head_dim makes n*D a multiple of 32.
    k_stride = head_dim + 8
    if page_size < 1:
        raise ValueError(f"page_size must be positive, got {page_size}")
    if block_n not in (16, 32, 64):
        raise ValueError(f"BLOCK_N must be 16, 32 or 64, got {block_n}")
    if block_threads not in (128, 256):
        raise ValueError(f"block_threads must be 128 or 256, got {block_threads}")
    if block_threads % 64 or block_threads % block_n:
        raise ValueError("thread and column mappings must divide evenly")
    if n_splits < 1 or n_splits > 128:
        raise ValueError(f"n_splits must be in 1..128, got {n_splits}")
    merge_slice = _merge_slice(head_dim)
    # Same predicate flydsl_qsa_paged_gqa_supported applies to the selected launch. Raising
    # here keeps a direct builder call from StopIteration on an empty gather
    # or from compiling a kernel that writes only a prefix of D.
    coverage = _paged_gqa_coverage_reason(head_dim, block_n, block_threads)
    if coverage is not None:
        raise ValueError(coverage)

    num_waves = block_threads // 64
    n_subtiles = block_n // 16
    qk_k = 32 if use_k32 else 16
    qk_vec = qk_k // 4
    qk_steps = head_dim // qk_k
    out_chunks = head_dim // (num_waves * 16)
    vec = 8
    d_chunks = head_dim // vec
    col_owners = block_threads // block_n
    gather_rounds = d_chunks // col_owners
    # Every gather round in flight costs 4 VGPRs. BN64 owns only two threads
    # per column, so it runs 16 rounds and holding them all pins 64 registers
    # for K and another 64 for the V prefetch that stays live across QK. Four
    # rounds in flight is enough to keep the memory pipe fed on the long
    # prefill shapes and measured best there; BN16 decode already runs two
    # rounds total, so it stays a single chunk and is structurally unchanged.
    gather_chunk = next(
        c for c in range(min(gather_rounds, 4), 0, -1) if gather_rounds % c == 0
    )
    n_gather_chunks = gather_rounds // gather_chunk
    gather_span = col_owners * vec
    # The V LDS image is a pure (token, dim) swizzle -- see the PV read below,
    # which never mentions the thread count. The only place the launch shape
    # leaks in is the ds_write2st64 immediate, so derive it here rather than
    # pinning it to the 128-thread case. Consecutive 8-element dim chunks sit
    # 32 tokens * 4 elements * 2 B = 256 B apart, a round advances by
    # col_owners chunks, and an st64 unit is 512 B.
    v_round_st64 = col_owners * 256 // 512
    # d+4 half of an 8-wide vector: 16*D elements, in st64 units. 16 at D=256,
    # 8 at D=128. A fixed +16 stores past the V tile at D=128.
    v_half_st64 = head_dim // 16
    # K LDS image. A dim chunk is
    # split three ways: ``owner`` picks one of the col_owners threads sharing
    # a token, and the rest splits into a quarter and a group whose radices
    # multiply to gather_rounds. One group slot holds a 16 B vector for every
    # thread, so the whole image is block_n * head_dim * 2 B for any launch shape.
    k_quarter_radix = min(4, gather_rounds)
    k_group_radix = gather_rounds // k_quarter_radix
    k_group_slot = block_threads * 16
    k_quarter_stride = k_group_radix * k_group_slot
    token_major_v = use_k32 and block_n == 16
    decode_tr_pv = token_major_v
    # Prefill gives V its own LDS region instead of overlaying the K tile.
    # Overlaying costs a barrier per tile to drain every wave's QK reads
    # before the first V store, which stalls the V gather behind QK. BN32
    # leaves enough LDS to just pay for the second region. Decode keeps the
    # overlay: its tile is a quarter the size and it uses a different V map.
    split_kv_lds = use_k32 and not token_major_v
    token_major_gather = _token_major_gather(split_kv_lds, block_n, block_threads)
    tokens_per_wave = 64 // col_owners
    v_elem_off = block_n * head_dim if split_kv_lds else 0
    v_pf_rounds = gather_rounds if split_kv_lds else gather_chunk
    v_pf_chunks = v_pf_rounds // gather_chunk
    # gfx942 overlays K and V. Prefetch only when one chunk is the whole
    # gather (BN16 decode). Holding a partial chunk across QK slowed BN32.
    gfx942_v_pf = (not use_k32) and n_gather_chunks == 1
    # PV splits the output dimension across waves, so every wave needs the
    # whole score tile and by default every wave recomputes all of QK. When
    # the token subtiles divide across waves each wave can instead compute
    # its own share and trade scores through LDS, which removes
    # (num_waves - 1) / num_waves of the QK MFMA. Scores are exchanged
    # pre-softmax so the existing per-wave max and sum reductions still see
    # all block_n tokens and need no cross-wave reduction.
    qk_split = not decode_tr_pv and num_waves > 1 and n_subtiles % num_waves == 0
    qk_sub_per_wave = n_subtiles // num_waves if qk_split else n_subtiles
    # One 4-wide f32 C fragment per lane per subtile.
    qk_score_slots = n_subtiles * 64 * 4 if qk_split else 1
    # Decode loads Q once per workgroup: each wave takes qk_steps / num_waves
    # K32 steps and the KV tile shares them. The gather map makes D a multiple
    # of 64 at 128 threads and of 128 at 256, so the steps always divide.
    q_load_steps = qk_steps // num_waves if decode_tr_pv else qk_steps

    def make_k_lds_view(k_arr, offset, shape):
        # gfx942 K tile. The offset selects this gather chunk.
        return fx.make_view(
            k_arr.ptr + offset,
            fx.make_layout(shape, (k_stride, 1)),
        )

    if token_major_gather:

        @fx.struct
        class SharedStorage:
            kv: fx.Array[BFloat16, block_n * head_dim + v_elem_off, 16]
            scores: fx.Array[Float32, qk_score_slots, 16]
            partial: fx.Array[Int32, num_waves, 4]
            live_masks: fx.Array[Int64, num_waves, 8]

    elif use_k32:

        @fx.struct
        class SharedStorage:
            kv: fx.Array[BFloat16, block_n * head_dim + v_elem_off, 16]
            scores: fx.Array[Float32, qk_score_slots, 16]
            partial: fx.Array[Int32, num_waves, 4]

    else:

        @fx.struct
        class SharedStorage:
            kv: fx.Array[BFloat16, block_n * k_stride, 16]
            scores: fx.Array[Float32, qk_score_slots, 16]
            partial: fx.Array[Int32, num_waves, 4]

    lds_bytes = dsl_size_of(SharedStorage)
    expected = _paged_gqa_lds_bytes(head_dim, block_n, block_threads, use_k32)
    if lds_bytes != expected:
        raise RuntimeError(
            f"split shared storage is {lds_bytes} bytes, "
            f"the host estimate is {expected}"
        )
    lds_reason = _paged_gqa_lds_reason(lds_bytes, use_k32)
    if lds_reason is not None:
        raise ValueError(lds_reason)

    @flyc.kernel(
        name="qsa_sparse_gqa_split_"
        + kernel_signature(
            hq=n_q_heads,
            hk=n_kv_heads,
            d=head_dim,
            ps=page_size,
            bn=block_n,
            blk=block_threads,
            ns=n_splits,
            qkk=qk_k,
            wide=int(wide_cache),
            **({"kvs": "x".join(str(s) for s in kv_strides)} if strided_wide else {}),
        ),
        known_block_size=[block_threads, 1, 1],
    )
    def split_kernel(
        q: fx.Tensor,
        k_cache: fx.Tensor,
        v_cache: fx.Tensor,
        indices: fx.Tensor,
        page_table: fx.Tensor,
        token_to_req: fx.Tensor,
        partial_out: fx.Tensor,
        partial_lse: fx.Tensor,
        out: fx.Tensor,
        n_sel: Int32,
        n_req: Int32,
        table_width: Int32,
        n_cache_blocks: Int32,
        softmax_scale_log2: Float32,
    ):
        row = fx.block_idx.x
        kv_h = fx.block_idx.y
        split = fx.block_idx.z
        tid = fx.thread_idx.x
        zero = Int32(0)
        one = Int32(1)
        page = Int32(page_size)
        thread_coord = fx.idx2crd(tid, fx.make_layout((num_waves, 64), (64, 1)))
        wave = Int32(thread_coord[0].unpack())
        lane = Int32(thread_coord[1].unpack())
        lane_m = lane % Int32(16)
        lane_kg = div_nonneg(lane, Int32(16))

        vec_layout = fx.make_layout(vec, 1)
        g_copy = buf_copy_atom(16, BFloat16)
        # Wide K/V gathers are per-lane 64-bit addresses. A buffer resource
        # has to be wave-uniform, so the same copy there becomes a
        # v_readfirstlane waterfall, one iteration per distinct page. The
        # buffer atom on a raw global view lowers to a global
        # ``cdna3.buffer_copy`` the legalizer rejects, so every K/V gather
        # has to take ``kv_copy``.
        kv_copy = (
            fx.make_copy_atom(fx.UniversalCopy128b(), BFloat16)
            if const_expr(wide_cache)
            else g_copy
        )
        lds_copy = fx.make_copy_atom(fx.UniversalCopy128b(), BFloat16)
        lds_copy64 = fx.make_copy_atom(fx.UniversalCopy64b(), BFloat16)
        kv_tile, kv_tv = fx.make_layout_tv(
            fx.make_layout((block_n, col_owners), (1, block_n)),
            fx.make_layout((1, vec), (vec, 1)),
        )
        kv_store = fx.make_tiled_copy(lds_copy, kv_tv, kv_tile).get_slice(tid)
        # A V# voffset is 32 bits. A cache that fits in 4 GiB keeps one
        # uniform descriptor. A larger cache is a separate compile: each
        # gathered row is a per-lane 64-bit address and a raw 128-bit load.
        # A descriptor on that address would serialize the gather. The two
        # bodies are not both traced. Invalid pages are clamped before the
        # address is formed, so the load does not rely on descriptor OOB-zero.
        if const_expr(wide_cache):
            k_base = buf_base_i64(k_cache)
            v_base = buf_base_i64(v_cache)
            row_ptr_ty = fx.PointerType.get(
                BFloat16.ir_type,
                address_space=fx.AddressSpace.Global,
                alignment=16,
            )
            page_elems64 = Int64(kv_strides[0])
            token_elems64 = Int64(kv_strides[1])
            head_elems64 = Int64(kv_strides[2])

            def kv_row(base, phys, page_off):
                addr = base + (
                    Int64(phys) * page_elems64
                    + Int64(page_off) * token_elems64
                    + Int64(kv_h) * head_elems64
                ) * Int64(2)
                flat = fx.Tensor(
                    fx.make_view(
                        fx.inttoptr(row_ptr_ty, addr),
                        fx.make_layout((head_dim,), (1,)),
                    )
                )
                return fx.logical_divide(flat, vec_layout)

        else:
            k_buf = fx.rocdl.make_buffer_tensor(k_cache)
            v_buf = fx.rocdl.make_buffer_tensor(v_cache)

        storage = fx.SharedAllocator().allocate(SharedStorage).peek()
        k_arr = storage.kv
        score_arr = storage.scores
        if const_expr(token_major_gather):
            live_masks = storage.live_masks.view(fx.make_layout(num_waves, 1))
        score_copy = fx.make_copy_atom(fx.UniversalCopy128b(), Float32)
        score_layout = fx.make_layout(4, 1)
        v_lds = storage.kv.view(
            fx.make_layout(
                (block_n, k_stride if not use_k32 else head_dim),
                (k_stride if not use_k32 else head_dim, 1),
            )
        )

        qk_mma = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, qk_k, BFloat16))
        pv_mma = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 16, BFloat16))
        qk_wave_mma = fx.make_tiled_mma(qk_mma, fx.make_layout((1, 1, 1), (0, 0, 0)))
        qk_b_atom = fx.make_copy_atom(
            fx.UniversalCopy128b() if qk_k == 32 else fx.UniversalCopy64b(),
            BFloat16,
        )
        qk_a_copy = fx.make_tiled_copy_A(qk_b_atom, qk_wave_mma).get_slice(lane)
        # K16 (gfx942) holds 4xbf16 per lane. The 16-byte gather atom lowers
        # that copy to `load i128` bitcast onto vector<4xbf16>, which LLVM
        # rejects. K32 (gfx950) is 8xbf16 and keeps the 16-byte atom.
        q_copy = g_copy if qk_k == 32 else buf_copy_atom(8, BFloat16)
        qk_q_copy = fx.make_tiled_copy_B(q_copy, qk_wave_mma).get_slice(lane)
        pv_b_atom = fx.make_copy_atom(
            (fx.rocdl.cdna4.LDSReadTrans(16, 64) if use_k32 else fx.UniversalCopy64b()),
            BFloat16,
        )

        def qk_mfma(a_vec, b_vec, c_vec):
            qk_a = fx.make_rmem_tensor(fx.make_layout(qk_vec, 1), BFloat16)
            qk_b = fx.make_rmem_tensor(fx.make_layout(qk_vec, 1), BFloat16)
            qk_c = fx.make_rmem_tensor(fx.make_layout(4, 1), Float32)
            fx.memref_store_vec(a_vec, qk_a)
            fx.memref_store_vec(b_vec, qk_b)
            fx.memref_store_vec(c_vec, qk_c)
            fx.gemm(qk_mma, qk_c, qk_a, qk_b, qk_c)
            return fx.Vector(fx.memref_load_vec(qk_c))

        def pv_mfma(a_vec, b_vec, c_vec):
            pv_a = fx.make_rmem_tensor(fx.make_layout(4, 1), BFloat16)
            pv_b = fx.make_rmem_tensor(fx.make_layout(4, 1), BFloat16)
            pv_c = fx.make_rmem_tensor(fx.make_layout(4, 1), Float32)
            fx.memref_store_vec(a_vec, pv_a)
            fx.memref_store_vec(b_vec, pv_b)
            fx.memref_store_vec(c_vec, pv_c)
            fx.gemm(pv_mma, pv_c, pv_a, pv_b, pv_c)
            return fx.Vector(fx.memref_load_vec(pv_c))

        def owner_spread(owner):
            # Under the token-major gather the owners of one token store in
            # one LDS pass, while each QK and PV read pass sees one or two
            # owners. Spread over three address bits, owners 0..3 differ in
            # both the low and the high pair, so the store stays spread at
            # 8 and at 16 lanes per pass.
            return owner ^ (owner * Int32(2))

        def v_token_slot(tok32, owner):
            return (
                tok32 ^ (owner_spread(owner) * Int32(4))
                if const_expr(token_major_gather)
                else tok32
            )

        def amd_k_elem(n_tok, d0):
            # Prefill K LDS address. Each lane owns one
            # token and one 8xbf16 vector; D chunks are permuted in 4x4
            # groups while the owner XORs the 128-bit bank address: bits 5:6
            # of tid, or ``owner_spread`` under the token-major gather.
            d_chunk = div_nonneg(d0, Int32(8))
            owner = d_chunk % Int32(col_owners)
            store_tid = n_tok + owner * Int32(block_n)
            rest = div_nonneg(d_chunk, Int32(col_owners))
            group = div_nonneg(rest, Int32(k_quarter_radix))
            quarter = rest % Int32(k_quarter_radix)
            base_bytes = store_tid * Int32(16)
            if const_expr(token_major_gather):
                base_bytes = base_bytes ^ (owner_spread(owner) * Int32(32))
            else:
                base_bytes = base_bytes ^ div_nonneg(store_tid & Int32(0x60), Int32(2))
            base_bytes = base_bytes ^ (group * Int32(64))
            byte_offset = (
                base_bytes
                + group * Int32(k_group_slot)
                + quarter * Int32(k_quarter_stride)
            )
            return div_nonneg(byte_offset, Int32(2))

        def amd_decode_k_elem(n_tok, d0):
            # Decode K (BN16, 8 KiB): one 16-byte unit per
            # (token, D-chunk), token-major, rotated by ``i ^ (i >> 5)``.
            # The 0xe0 mask and the 0x80/+4096 second-round terms
            # are that one rotation seen through a 256-thread gather; in
            # flattened form the image depends only on the tile, so any lane
            # count that tiles ``block_n`` fills the same LDS bytes.
            flat = div_nonneg(d0, Int32(8)) * Int32(block_n) + n_tok
            return (flat ^ div_nonneg(flat, Int32(block_n * 2))) * Int32(8)

        def amd_decode_v_pack(n_tok, d0):
            # Decode V (BN16, 8 KiB): the same flattening at 8-byte
            # granularity with the half-chunk as the fastest axis, rotated by
            # ``i ^ (i >> 6)``. At 256 threads that rotation is the four
            # addresses ``A``, ``A^8``, ``(A^64)+4096``, and ``(A^0x48)+4096``.
            d_chunk = div_nonneg(d0, Int32(8))
            half = div_nonneg(d0 % Int32(8), Int32(4))
            vflat = (d_chunk * Int32(block_n) + n_tok) * Int32(2) + half
            return (vflat ^ div_nonneg(vflat, Int32(block_n * 4))) * Int32(4)

        def amd_k_off(n_tok, d0):
            return (
                amd_decode_k_elem(n_tok, d0)
                if const_expr(decode_tr_pv)
                else amd_k_elem(n_tok, d0)
            )

        def load_amd_k8(n_tok, d0):
            src = fx.make_view(k_arr.ptr + amd_k_off(n_tok, d0), fx.make_layout(8, 1))
            frag = fx.make_rmem_tensor(fx.make_layout(8, 1), BFloat16)
            fx.copy(lds_copy, src, frag)
            return fx.Vector(fx.memref_load_vec(frag))

        def store_amd_v4(elem_off, vec4):
            dst = fx.make_view(
                k_arr.ptr + elem_off,
                fx.make_layout(4, 1),
            )
            frag = fx.make_rmem_tensor(fx.make_layout(4, 1), BFloat16)
            fx.memref_store_vec(vec4, frag)
            fx.copy(lds_copy64, frag, dst)

        req = token_to_req[row]
        valid_req = (req >= zero) & (req < n_req)
        safe_req = valid_req.select(req, zero)
        # -1 is padding, and it is usually a suffix, but a live token may
        # sit behind a masked column. Prefill stops at the last nonnegative
        # index so the suffix is not gathered, and keeps every hole in front
        # of it. A live final column is the whole width: one load, no scan.
        # The result is the same on every lane, so the tile loop and its
        # barriers stay workgroup-uniform. Decode keeps the full width: its
        # splits are cut from that width on the host, and the scan cost more
        # than the masked suffix tiles it skipped.
        if const_expr(not decode_tr_pv):
            scan_partial = storage.partial.view(fx.make_layout(num_waves, 1))

        def _scan_last_valid(partial):
            span = div_nonneg(n_sel + Int32(block_threads - 1), Int32(block_threads))
            none = Int32(-1)
            for _i, state in range(0, span, 1, init=[none]):
                mine = Int32(state[0])
                col_i = tid + Int32(_i) * Int32(block_threads)
                in_width = col_i < n_sel
                tok = indices[row, in_width.select(col_i, zero)]
                mine = (in_width & (tok >= zero)).select(col_i, mine)
                scan_state = yield [mine]
            val = Int32(scan_state)
            for sh in (32, 16, 8, 4, 2, 1):
                peer = fx.gpu.shuffle_xor(val, sh, 64)
                val = fx.max(val, peer)
            # Every lane of the wave holds the same max, so the store is uniform.
            partial[wave] = val
            gpu.barrier()
            last = Int32(partial[0])
            for w in range_constexpr(num_waves):
                if const_expr(w > 0):
                    other = Int32(partial[Int32(w)])
                    last = fx.max(last, other)
            return last + one

        @flyc.jit
        def _row_valid_cols():
            cols = zero
            if n_sel > zero:
                cols = n_sel
                if indices[row, n_sel - one] < zero:
                    cols = _scan_last_valid(scan_partial)
            return cols

        if const_expr(decode_tr_pv):
            row_cols = n_sel
        else:
            row_cols = _row_valid_cols()
        total_tiles = div_nonneg(n_sel + Int32(block_n - 1), Int32(block_n))
        tile_start = div_nonneg(split * total_tiles, Int32(n_splits))
        tile_end = div_nonneg((split + one) * total_tiles, Int32(n_splits))
        row_tiles = div_nonneg(row_cols + Int32(block_n - 1), Int32(block_n))
        tile_end = fx.min(tile_end, row_tiles)
        col_start = tile_start * Int32(block_n)
        col_end_unclamped = tile_end * Int32(block_n)
        col_end = fx.min(col_end_unclamped, row_cols)
        if const_expr(token_major_gather):
            col = div_nonneg(tid, Int32(col_owners))
            chunk_owner = tid % Int32(col_owners)
        else:
            col = tid % Int32(block_n)
            chunk_owner = div_nonneg(tid, Int32(block_n))

        def tile_column(tile_i32):
            """This lane's column in ``tile_i32``, clamped to stay in bounds.

            Tiles past the split's last one clamp to ``col_start`` and report
            ``in_col`` false, so prefetching past the end is safe and masks off.
            """
            col_i = col_start + tile_i32 * Int32(block_n) + col
            in_col = col_i < col_end
            return in_col.select(col_i, col_start), in_col

        def load_index(tile_i32):
            """Issue a tile's index load. Not consumed by the caller."""
            safe_col, _in_col = tile_column(tile_i32)
            return indices[row, safe_col]

        def logical_page_of(tok):
            safe_tok = (tok >= zero).select(tok, zero)
            lp = div_nonneg(safe_tok, page)
            return lp, safe_tok - lp * page

        def load_page(tok):
            """Issue a tile's page-table load. Not consumed by the caller."""
            lp, _off = logical_page_of(tok)
            return page_table[safe_req, (lp < table_width).select(lp, zero)]

        def resolve(tok, tile_i32, phys):
            """Rebuild a tile's masks once its page load has landed."""
            _sc, in_col = tile_column(tile_i32)
            lp, page_off_i = logical_page_of(tok)
            phys_live = (phys >= zero) & (phys < n_cache_blocks)
            live = valid_req & in_col & (tok >= zero) & (lp < table_width) & phys_live
            return phys_live.select(phys, zero), page_off_i, live

        def gather_decode_kv(safe_phys, page_off_i):
            """One decode tile's K then V gather vectors, issued for the next tile."""
            if const_expr(wide_cache):
                k_row = kv_row(k_base, safe_phys, page_off_i)
                v_row = kv_row(v_base, safe_phys, page_off_i)
            else:
                k_row = fx.logical_divide(
                    fx.slice(k_buf, (safe_phys, page_off_i, kv_h, None)), vec_layout
                )
                v_row = fx.logical_divide(
                    fx.slice(v_buf, (safe_phys, page_off_i, kv_h, None)), vec_layout
                )
            vecs = []
            for row_view in (k_row, v_row):
                for gr in range_constexpr(gather_rounds):
                    d_chunk = chunk_owner + Int32(gr * col_owners)
                    src = fx.slice(row_view, (None, d_chunk))
                    frag = fx.make_fragment_like(src)
                    fx.copy(kv_copy, src, frag)
                    vecs.append(fx.Vector(fx.memref_load_vec(frag)))
            return vecs

        # The first tile's addresses are a three-deep dependent chain:
        # token_to_req and indices, then page_table, then k_cache. Q depends on
        # none of it, but masking Q needs Q's data, so leaving that wait ahead
        # of the index loads stretched the chain by a whole round trip. Issue
        # the indices first and let the Q block cover their latency.
        tok0 = load_index(Int32(0))
        tok1 = load_index(Int32(1))
        # Decode gathers K/V a tile ahead, so its addresses run a tile deeper.
        tok2 = load_index(Int32(2)) if const_expr(decode_tr_pv) else None

        # Form Q as the B operand of K @ Q^T. This makes the QK C fragment
        # token-major in registers, which is already the PV A fragment map.
        # Issue the loads, then the page-table load, then mask: the masking is
        # the only prologue work long enough to cover a page-table round trip.
        q_live = lane_m < Int32(group_size)
        # The MFMA tile is 16 rows. A shorter group would address the next
        # group's heads, or past q, and only mask them after the load.
        # One uniform descriptor covers this row's live group; the 16-row
        # copy is unchanged and hardware-zeros the padding rows.
        q_head = row * Int32(n_q_heads) + kv_h * Int32(group_size)
        q_ptr_ty = fx.PointerType.get(
            BFloat16.ir_type,
            address_space=fx.AddressSpace.Global,
            alignment=16,
        )
        q_group = fx.rocdl.make_buffer_tensor(
            fx.make_view(
                fx.inttoptr(
                    q_ptr_ty,
                    buf_base_i64(q) + Int64(q_head) * Int64(head_dim * 2),
                ),
                fx.make_layout((group_size, head_dim), (head_dim, 1)),
            ),
            max_size=False,
            num_records_bytes=group_size * head_dim * 2,
        )
        q_frags = []
        for j in range_constexpr(q_load_steps):
            if const_expr(decode_tr_pv):
                q_k0 = (wave * Int32(q_load_steps) + Int32(j)) * Int32(qk_k)
            else:
                q_k0 = Int32(j * qk_k)
            q_tile = fx.make_view(
                fx.get_iter(q_group) + q_k0,
                fx.make_layout((16, qk_k), (head_dim, 1)),
            )
            q_src = qk_q_copy.partition_S(q_tile)
            q_frag = fx.make_fragment_like(q_src)
            fx.copy(q_copy, q_src, q_frag)
            q_frags.append(q_frag)

        # Pin the masking below the loads. Left alone the scheduler sinks the
        # index loads under the first Q wait to recycle Q's registers, which
        # puts a whole round trip between them and the page-table load that
        # needs them. Only VMEM reads may cross, so the page-table load still
        # floats up to the moment its index lands. Decode only: prefill has
        # enough tiles to hide the chain and loses 6% at L32768 if pinned.
        if const_expr(decode_tr_pv):
            # sched_barrier is not in the stable rocdl export. sched_vmem is
            # a counted group barrier, not this mask.
            fx.rocdl.sched_barrier("vmem_read")
        phys0 = load_page(tok0)
        phys1 = load_page(tok1) if const_expr(decode_tr_pv) else None
        if const_expr(decode_tr_pv):
            # Keep phys0/phys1 ahead of the Q LDS stores so the page-table
            # round trip overlaps with ds_write_b128 and s_barrier.
            fx.rocdl.sched_barrier(0)

        # The 16-row Q tile is exactly the BN16 KV tile, (step, lane)-major so
        # every write and read is one conflict-free 16-byte lane vector. The
        # first tile's opening barrier keeps the K store behind these reads.
        q_lds_layout = fx.make_layout(qk_vec, 1)
        if const_expr(decode_tr_pv):
            for j in range_constexpr(q_load_steps):
                q_slot = (wave * Int32(q_load_steps) + Int32(j)) * Int32(64) + lane
                q_st = fx.make_rmem_tensor(q_lds_layout, BFloat16)
                fx.memref_store_vec(fx.Vector(fx.memref_load_vec(q_frags[j])), q_st)
                fx.copy(
                    lds_copy,
                    q_st,
                    fx.make_view(k_arr.ptr + q_slot * Int32(qk_vec), q_lds_layout),
                )
            gpu.barrier()

        q_regs = []
        if const_expr(not decode_tr_pv):
            for ks in range_constexpr(qk_steps):
                q_vec = fx.Vector(fx.memref_load_vec(q_frags[ks]))
                q_regs.append(
                    fx.Vector.from_elements(
                        [
                            q_live.select(q_vec[i].to(Float32), Float32(0.0)).to(
                                BFloat16
                            )
                            for i in range_constexpr(qk_vec)
                        ],
                        BFloat16,
                    )
                )
        # See ``_NEG_INF``. The carried max stays -inf until a finite score
        # arrives; ``m_exp`` below is only the exponent base.
        neg_inf = Float32(_NEG_INF)
        zero_f = Float32(0.0)
        init_acc = [fx.Vector.filled(4, 0.0, Float32) for _ in range(out_chunks)]
        init_acc.append(neg_inf)
        init_acc.append(zero_f)

        def tile_body(safe_phys, page_off_i, live, state, kv_pre=None):
            """``kv_pre`` is decode's prefetched K then V gather vectors."""
            gpu.barrier()

            # Both sides assign the row. A const_expr branch that assigns
            # only one side does not leak the name to the code below.
            if const_expr(wide_cache):
                v_row = kv_row(v_base, safe_phys, page_off_i)
            else:
                v_row = fx.logical_divide(
                    fx.slice(v_buf, (safe_phys, page_off_i, kv_h, None)),
                    vec_layout,
                )

            if const_expr(wide_cache):
                k_row = kv_row(k_base, safe_phys, page_off_i)
            else:
                k_row = fx.logical_divide(
                    fx.slice(k_buf, (safe_phys, page_off_i, kv_h, None)),
                    vec_layout,
                )
            for gc in range_constexpr(n_gather_chunks):
                k_frags = []
                for j in range_constexpr(gather_chunk):
                    if const_expr(not decode_tr_pv):
                        gr = gc * gather_chunk + j
                        d_chunk = chunk_owner + Int32(gr * col_owners)
                        k_src = fx.slice(k_row, (None, d_chunk))
                        k_frag = fx.make_fragment_like(k_src)
                        fx.copy(kv_copy, k_src, k_frag)
                        k_frags.append(k_frag)
                for j in range_constexpr(gather_chunk):
                    gr = gc * gather_chunk + j
                    k_vec = live.select(
                        (
                            kv_pre[gr]
                            if const_expr(decode_tr_pv)
                            else fx.Vector(fx.memref_load_vec(k_frags[j]))
                        ),
                        fx.Vector.filled(vec, 0.0, BFloat16),
                    )
                    if const_expr(use_k32):
                        d_chunk = chunk_owner + Int32(gr * col_owners)
                        k_dst = fx.make_view(
                            k_arr.ptr + amd_k_off(col, d_chunk * Int32(8)),
                            fx.make_layout(8, 1),
                        )
                        k_store_frag = fx.make_rmem_tensor(
                            fx.make_layout(8, 1), BFloat16
                        )
                        fx.memref_store_vec(k_vec, k_store_frag)
                        fx.copy(lds_copy, k_store_frag, k_dst)
                    else:
                        k_tile = make_k_lds_view(
                            k_arr,
                            Int32(gr * gather_span),
                            (block_n, gather_span),
                        )
                        k_dst = kv_store.partition_D(k_tile)
                        k_store_frag = fx.make_fragment_like(k_dst)
                        fx.memref_store_vec(k_vec, k_store_frag)
                        fx.copy(lds_copy, k_store_frag, k_dst)
            if const_expr(token_major_gather):
                # Every wave scores all block_n tokens but holds only its
                # own, so the masks cross waves here. The read sits after
                # the V-store barrier and before the next tile's opening
                # one, so the slot needs no barrier of its own. ballot has
                # no stable export. The i64 result is the wave64 mask.
                live_masks[wave] = Int64(fx.rocdl.ballot(Int64.ir_type, live))
            gpu.barrier()

            # V rounds issued ahead of QK, so their latency lands under the
            # MFMA block. Every round in flight costs 4 VGPRs, so when V
            # overlays K the prefetch is one chunk deep; with a separate V
            # region there is no aliasing barrier to sit behind and the whole
            # gather can ride across QK, which is where the memory-level
            # parallelism comes from. gfx942 overlays too, but a partial
            # chunk held across QK slowed BN32 prefill, so gfx942_v_pf is
            # set only when that one chunk is the whole gather.
            v_frags_pf = []
            if (
                const_expr(use_k32)
                and const_expr(not decode_tr_pv)
                or const_expr(gfx942_v_pf)
            ):
                for gr in range_constexpr(v_pf_rounds):
                    d_chunk = chunk_owner + Int32(gr * col_owners)
                    v_src = fx.slice(v_row, (None, d_chunk))
                    v_frag = fx.make_fragment_like(v_src)
                    fx.copy(kv_copy, v_src, v_frag)
                    v_frags_pf.append(v_frag)

            # Compute K @ Q^T. The transposed QK C map is token-major in each
            # lane and can feed PV A without a P-LDS or bpermute transpose.
            qk_local = []
            for ngl in range_constexpr(qk_sub_per_wave):
                if const_expr(qk_split):
                    n0 = (wave * Int32(qk_sub_per_wave) + Int32(ngl)) * Int32(16)
                else:
                    n0 = Int32(ngl * 16)
                acc4 = fx.Vector.filled(4, 0.0, Float32)
                if const_expr(use_k32):
                    n_tok = n0 + lane_m
                    k_vecs = [
                        load_amd_k8(n_tok, Int32(ks * qk_k) + lane_kg * Int32(8))
                        for ks in range_constexpr(qk_steps)
                    ]
                    fx.rocdl.sched_barrier(0)
                    for ks in range_constexpr(qk_steps):
                        acc4 = qk_mfma(k_vecs[ks], fx.Vector(q_regs[ks]), acc4)
                else:
                    k_row_bytes = Int32(k_stride)
                    sA = make_k_lds_view(k_arr, n0 * k_row_bytes, (16, qk_k))
                    a_src = qk_a_copy.partition_S(sA)
                    a_frag = fx.make_fragment_like(a_src)
                    fx.copy(qk_b_atom, a_src, a_frag)
                    for ks in range_constexpr(qk_steps - 1):
                        sA_n = make_k_lds_view(
                            k_arr,
                            n0 * k_row_bytes + Int32((ks + 1) * qk_k),
                            (16, qk_k),
                        )
                        a_src_n = qk_a_copy.partition_S(sA_n)
                        a_frag_n = fx.make_fragment_like(a_src_n)
                        fx.copy(qk_b_atom, a_src_n, a_frag_n)
                        acc4 = qk_mfma(
                            fx.Vector(fx.memref_load_vec(a_frag)),
                            fx.Vector(q_regs[ks]),
                            acc4,
                        )
                        a_frag = a_frag_n
                    acc4 = qk_mfma(
                        fx.Vector(fx.memref_load_vec(a_frag)),
                        fx.Vector(q_regs[qk_steps - 1]),
                        acc4,
                    )
                qk_local.append(acc4)

            if const_expr(qk_split):
                # Publish this wave's subtiles. The two barriers already in
                # the V path separate this write from the read below, so the
                # exchange costs no extra synchronization.
                for ngl in range_constexpr(qk_sub_per_wave):
                    ng_rt = wave * Int32(qk_sub_per_wave) + Int32(ngl)
                    sc_frag = fx.make_rmem_tensor(score_layout, Float32)
                    fx.memref_store_vec(qk_local[ngl], sc_frag)
                    fx.copy(
                        score_copy,
                        sc_frag,
                        fx.make_view(
                            score_arr.ptr + ng_rt * Int32(256) + lane * Int32(4),
                            score_layout,
                        ),
                    )

            if const_expr(not split_kv_lds):
                # K and V share one MMA scratch, so every wave must finish
                # its QK reads before any lane overlays that storage with V.
                gpu.barrier()
            if const_expr(decode_tr_pv):
                for gr in range_constexpr(gather_rounds):
                    v_vec = live.select(
                        kv_pre[gather_rounds + gr],
                        fx.Vector.filled(vec, 0.0, BFloat16),
                    )
                    d0 = (chunk_owner + Int32(gr * col_owners)) * Int32(8)
                    a0 = amd_decode_v_pack(col, d0)
                    a1 = amd_decode_v_pack(col, d0 + Int32(4))
                    lo = fx.Vector.from_elements(
                        [v_vec[i] for i in range_constexpr(4)], BFloat16
                    )
                    hi = fx.Vector.from_elements(
                        [v_vec[i + 4] for i in range_constexpr(4)], BFloat16
                    )
                    store_amd_v4(a0, lo)
                    store_amd_v4(a1, hi)
                gpu.barrier()
            elif const_expr(use_k32):
                store_elem = (
                    v_token_slot(col % Int32(32), chunk_owner) * Int32(4)
                    + chunk_owner * Int32(128)
                    + div_nonneg(col, Int32(32)) * Int32(32 * head_dim)
                )
                # Byte address of this lane's V slot. ptrtoint includes the
                # kv symbol base; an offset from LDS 0 matches only while
                # that symbol is placed at byte 0.
                store_addr = Int32(
                    fx.ptrtoint(k_arr.ptr + store_elem + Int32(v_elem_off))
                )
                for gc in range_constexpr(n_gather_chunks):
                    if const_expr(gc < v_pf_chunks):
                        base = gc * gather_chunk
                        v_chunk = v_frags_pf[base : base + gather_chunk]
                    else:
                        v_chunk = []
                        for j in range_constexpr(gather_chunk):
                            d_chunk = chunk_owner + Int32(
                                (gc * gather_chunk + j) * col_owners
                            )
                            v_src = fx.slice(v_row, (None, d_chunk))
                            v_frag = fx.make_fragment_like(v_src)
                            fx.copy(kv_copy, v_src, v_frag)
                            v_chunk.append(v_frag)
                    for j in range_constexpr(gather_chunk):
                        gr = gc * gather_chunk + j
                        v_vec = live.select(
                            fx.Vector(fx.memref_load_vec(v_chunk[j])),
                            fx.Vector.filled(vec, 0.0, BFloat16),
                        )
                        lo = fx.Vector.from_elements(
                            [v_vec[i] for i in range_constexpr(4)], BFloat16
                        ).bitcast(fx.Int64)[0]
                        hi = fx.Vector.from_elements(
                            [v_vec[i + 4] for i in range_constexpr(4)], BFloat16
                        ).bitcast(fx.Int64)[0]
                        # One base VGPR. Round gr advances d by col_owners
                        # chunks, i.e. col_owners * 256 B, which is
                        # col_owners/2 st64 units; hi is the d+4 half at
                        # v_half_st64 (16*D elements).
                        _ds_write2st64_b64(
                            store_addr,
                            lo,
                            hi,
                            offset0=gr * v_round_st64,
                            offset1=gr * v_round_st64 + v_half_st64,
                        )
                gpu.barrier()
            elif const_expr(gfx942_v_pf):
                for gc in range_constexpr(n_gather_chunks):
                    base = gc * gather_chunk
                    v_chunk = v_frags_pf[base : base + gather_chunk]
                    for j in range_constexpr(gather_chunk):
                        gr = gc * gather_chunk + j
                        v_vec = live.select(
                            fx.Vector(fx.memref_load_vec(v_chunk[j])),
                            fx.Vector.filled(vec, 0.0, BFloat16),
                        )
                        v_tile = fx.make_view(
                            fx.get_iter(v_lds) + Int32(gr * gather_span),
                            fx.make_layout((block_n, gather_span), (k_stride, 1)),
                        )
                        v_dst = kv_store.partition_D(v_tile)
                        v_store_frag = fx.make_fragment_like(v_dst)
                        fx.memref_store_vec(v_vec, v_store_frag)
                        fx.copy(lds_copy, v_store_frag, v_dst)
                gpu.barrier()
            elif const_expr(not use_k32):
                for gr in range_constexpr(gather_rounds):
                    d_chunk = chunk_owner + Int32(gr * col_owners)
                    v_src = fx.slice(v_row, (None, d_chunk))
                    v_frag = fx.make_fragment_like(v_src)
                    fx.copy(kv_copy, v_src, v_frag)
                    v_vec = live.select(
                        fx.Vector(fx.memref_load_vec(v_frag)),
                        fx.Vector.filled(vec, 0.0, BFloat16),
                    )
                    v_tile = fx.make_view(
                        fx.get_iter(v_lds) + Int32(gr * gather_span),
                        fx.make_layout((block_n, gather_span), (k_stride, 1)),
                    )
                    v_dst = kv_store.partition_D(v_tile)
                    v_store_frag = fx.make_fragment_like(v_dst)
                    fx.memref_store_vec(v_vec, v_store_frag)
                    fx.copy(lds_copy, v_store_frag, v_dst)
                gpu.barrier()

            if const_expr(qk_split):
                qk_accs = []
                for ng in range_constexpr(n_subtiles):
                    sc_frag = fx.make_rmem_tensor(score_layout, Float32)
                    fx.copy(
                        score_copy,
                        fx.make_view(
                            score_arr.ptr + Int32(ng * 256) + lane * Int32(4),
                            score_layout,
                        ),
                        sc_frag,
                    )
                    qk_accs.append(fx.Vector(fx.memref_load_vec(sc_frag)))
            else:
                qk_accs = qk_local

            m_prev = Float32(state[out_chunks])
            l_prev = Float32(state[out_chunks + 1])
            tile_max = neg_inf
            scores = []
            score_lives = []
            live_bits = Int64(0)
            if const_expr(decode_tr_pv):
                # ballot has no stable export. The i64 result is the wave64 mask.
                live_bits = Int64(fx.rocdl.ballot(Int64.ir_type, live))
            for ng in range_constexpr(n_subtiles):
                sc = []
                lives = []
                if const_expr(token_major_gather):
                    # Token n is live in lane (n % tokens_per_wave) *
                    # col_owners of wave n // tokens_per_wave.
                    sub_bits = Int64(live_masks[Int32(ng * 16 // tokens_per_wave)])
                else:
                    sub_bits = live_bits
                sub_base = ng * 16 % tokens_per_wave
                for i in range_constexpr(4):
                    n = Int32(ng * 16) + lane_kg * Int32(4) + Int32(i)
                    if const_expr(decode_tr_pv):
                        score_live = ((live_bits >> Int64(n)) & Int64(1)) != Int64(0)
                    elif const_expr(token_major_gather):
                        bit = (Int32(sub_base) + lane_kg * Int32(4) + Int32(i)) * Int32(
                            col_owners
                        )
                        score_live = ((sub_bits >> Int64(bit)) & Int64(1)) != Int64(0)
                    else:
                        score_live = (
                            gpu.shuffle_idx(live.select(one, zero), n, Int32(64))
                            != zero
                        )
                    score = qk_accs[ng][i] * softmax_scale_log2
                    score = score_live.select(score, neg_inf)
                    sc.append(score)
                    lives.append(score_live)
                    tile_max = fx.max(tile_max, score, fastmath="nnan")
                scores.append(sc)
                score_lives.append(lives)
            tile_peer = fx.gpu.shuffle_xor(tile_max, 32, 64)
            tile_max = fx.max(tile_max, tile_peer, fastmath="nnan")
            tile_peer = fx.gpu.shuffle_xor(tile_max, 16, 64)
            tile_max = fx.max(tile_max, tile_peer, fastmath="nnan")
            m_new = fx.max(m_prev, tile_max, fastmath="nnan")
            # ninf folds `x == -inf` to false. The persisted max stays -inf
            # on a fully masked row; exp2 subtracts the finite stand-in.
            with fastmath(None):
                row_alive = m_new > neg_inf
                hist_empty = m_prev == neg_inf
            m_exp = row_alive.select(m_new, zero_f)
            m_prev_exp = hist_empty.select(m_exp, m_prev)
            alpha = hist_empty.select(zero_f, fxmath.exp2(m_prev_exp - m_exp))
            # A zero denominator has nothing to carry.
            alpha = (l_prev == zero_f).select(zero_f, alpha)
            p_sum = Float32(0.0)
            p_vecs = []
            for ng in range_constexpr(n_subtiles):
                probs = []
                for i in range_constexpr(4):
                    live_score = score_lives[ng][i].select(scores[ng][i], m_exp)
                    p = score_lives[ng][i].select(
                        fxmath.exp2(live_score - m_exp), zero_f
                    )
                    p_sum = p_sum + p
                    if const_expr(decode_tr_pv):
                        probs.append(p)
                    else:
                        probs.append(p.to(BFloat16))
                if const_expr(decode_tr_pv):
                    # Pack P as the MFMA-B fragment directly. Building four
                    # scalar bf16 elements made LLVM add two v_perm ops.
                    # cvt_pk_bf16_f32 has no stable export; cvt_sr_f32_to_bf16
                    # converts one value.
                    p_lo = fx.rocdl.cvt_pk_bf16_f32(probs[0], probs[1])
                    p_hi = fx.rocdl.cvt_pk_bf16_f32(probs[2], probs[3])
                    p_vecs.append(
                        fx.Vector.from_elements(
                            [Int32(p_lo), Int32(p_hi)], Int32
                        ).bitcast(BFloat16)
                    )
                else:
                    p_vecs.append(fx.Vector.from_elements(probs, BFloat16))
            p_peer = fx.gpu.shuffle_xor(p_sum, 32, 64)
            p_sum = p_sum + p_peer
            p_peer = fx.gpu.shuffle_xor(p_sum, 16, 64)
            p_sum = p_sum + p_peer
            l_new = l_prev * alpha + p_sum
            h0 = lane_kg * Int32(4)
            if const_expr(decode_tr_pv):
                # Decode's second dot: V is MFMA A and P is
                # B, so output C is four D values on the head lane. Alpha is
                # already scalar on that lane; no head gather is required.
                alpha4 = fx.Vector.from_elements([alpha], Float32).broadcast_to(4)
            else:
                alpha4 = fx.Vector.from_elements(
                    [
                        gpu.shuffle_idx(alpha, h0 + Int32(i), Int32(64))
                        for i in range_constexpr(4)
                    ],
                    Float32,
                )
            pv_k32 = use_k32 and n_subtiles >= 2 and n_subtiles % 2 == 0
            next_acc = []
            if const_expr(use_k32):
                v_all = []
                for c in range_constexpr(out_chunks):
                    d_base = wave * Int32(head_dim // num_waves) + Int32(c * 16)
                    v_ops = []
                    for ng in range_constexpr(n_subtiles):
                        src_n = (
                            Int32(ng * 16)
                            + lane_kg * Int32(4)
                            + div_nonneg(lane_m, Int32(4))
                        )
                        src_d = d_base + (lane_m % Int32(4)) * Int32(4)
                        if const_expr(decode_tr_pv):
                            src = fx.make_view(
                                k_arr.ptr + amd_decode_v_pack(src_n, src_d),
                                fx.make_layout(4, 1),
                            )
                        else:
                            # ds_read_tr16 transposes a 16-lane x 4-bf16
                            # footprint. Lane t must source token t//4 and
                            # dimensions (t%4)*4 so its output is four tokens
                            # at this lane's output dimension.
                            src_owner = div_nonneg(src_d, Int32(8)) % Int32(col_owners)
                            src_off = (
                                Int32(v_elem_off)
                                + src_d % Int32(4)
                                + v_token_slot(src_n % Int32(32), src_owner) * Int32(4)
                                + div_nonneg(src_d, Int32(8)) * Int32(128)
                                + (div_nonneg(src_d, Int32(4)) % Int32(2))
                                * Int32(16 * head_dim)
                                + div_nonneg(src_n, Int32(32)) * Int32(32 * head_dim)
                            )
                            src = fx.make_view(
                                k_arr.ptr + src_off, fx.make_layout(4, 1)
                            )
                        b_frag = fx.make_rmem_tensor(fx.make_layout(4, 1), BFloat16)
                        fx.copy(pv_b_atom, src, b_frag)
                        v_ops.append(b_frag)
                    v_all.append(v_ops)
                fx.rocdl.sched_barrier(0)
                if const_expr(pv_k32):
                    p_pairs = []
                    for ngp in range_constexpr(n_subtiles // 2):
                        p0 = p_vecs[2 * ngp].bitcast(Int32)
                        p1 = p_vecs[2 * ngp + 1].bitcast(Int32)
                        p_pairs.append(
                            fx.Vector.from_elements(
                                [p0[0], p0[1], p1[0], p1[1]], Int32
                            ).bitcast(BFloat16)
                        )
                    for c in range_constexpr(out_chunks):
                        acc4 = fx.Vector(state[c]) * alpha4
                        for ngp in range_constexpr(n_subtiles // 2):
                            v0 = fx.Vector(
                                fx.memref_load_vec(v_all[c][2 * ngp])
                            ).bitcast(Int32)
                            v1 = fx.Vector(
                                fx.memref_load_vec(v_all[c][2 * ngp + 1])
                            ).bitcast(Int32)
                            v_vec8 = fx.Vector.from_elements(
                                [v0[0], v0[1], v1[0], v1[1]], Int32
                            ).bitcast(BFloat16)
                            if const_expr(decode_tr_pv):
                                acc4 = qk_mfma(v_vec8, p_pairs[ngp], acc4)
                            else:
                                acc4 = qk_mfma(p_pairs[ngp], v_vec8, acc4)
                        next_acc.append(acc4)
                else:
                    for c in range_constexpr(out_chunks):
                        acc4 = fx.Vector(state[c]) * alpha4
                        for ng in range_constexpr(n_subtiles):
                            v_vec = fx.Vector(fx.memref_load_vec(v_all[c][ng]))
                            if const_expr(decode_tr_pv):
                                # V @ P^T: A owns D rows and B owns query heads. The
                                # resulting C fragment is D-in-vector/head-on-lane.
                                acc4 = pv_mfma(v_vec, p_vecs[ng], acc4)
                            else:
                                acc4 = pv_mfma(p_vecs[ng], v_vec, acc4)
                        next_acc.append(acc4)
            else:
                for c in range_constexpr(out_chunks):
                    d = wave * Int32(head_dim // num_waves) + Int32(c * 16) + lane_m
                    acc4 = fx.Vector(state[c]) * alpha4
                    v_ops = []
                    for ng in range_constexpr(n_subtiles):
                        n0 = Int32(ng * 16) + lane_kg * Int32(4)
                        v_ops.append(
                            fx.Vector.from_elements(
                                [
                                    v_lds[n0, d],
                                    v_lds[n0 + one, d],
                                    v_lds[n0 + Int32(2), d],
                                    v_lds[n0 + Int32(3), d],
                                ],
                                BFloat16,
                            )
                        )
                    for ng in range_constexpr(n_subtiles):
                        acc4 = pv_mfma(p_vecs[ng], v_ops[ng], acc4)
                    next_acc.append(acc4)
            return next_acc + [m_new, l_new]

        # Software-pipelined address resolution. Each iteration issues the
        # index two tiles ahead and the page one tile ahead; neither is read
        # in the iteration that issues it, so both round trips are covered by
        # a whole tile body instead of stalling in front of the K/V gather.
        # The three carried registers ride behind the accumulator so the
        # epilogue's ``results`` indices are unchanged.
        #
        # Decode runs only a few BN16 tiles per workgroup at one wave per
        # SIMD, so a K/V gather issued in its own tile stalls the QK behind a
        # whole round trip. It runs every stage one tile deeper instead: the
        # index three tiles ahead, the page two ahead, and the K/V gather one
        # ahead. The carry adds the next tile's live mask and gather vectors.
        def decode_prologue():
            safe_phys0, page_off0, live0 = resolve(tok0, zero, phys0)
            return [tok1, tok2, phys1, live0.select(one, zero)] + gather_decode_kv(
                safe_phys0, page_off0
            )

        carry_off = out_chunks + 2
        n_tiles = tile_end - tile_start
        n_tiles = (tile_end > tile_start).select(n_tiles, zero)
        if const_expr(decode_tr_pv):
            loop_carry = decode_prologue()
            # Keep tile 0's K/V global loads ahead of the Q LDS reads so the
            # k_cache/v_cache s_load lgkmcnt wait does not also drain 8
            # ds_read_b128s; the LDS reads then hide behind the K/V gather.
            # q_group's bounded descriptor already hardware-zeros padding rows.
            fx.rocdl.sched_barrier(0)
            for ks in range_constexpr(qk_steps):
                q_ld = fx.make_rmem_tensor(q_lds_layout, BFloat16)
                fx.copy(
                    lds_copy,
                    fx.make_view(
                        k_arr.ptr + (Int32(ks * 64) + lane) * Int32(qk_vec),
                        q_lds_layout,
                    ),
                    q_ld,
                )
                q_regs.append(fx.Vector(fx.memref_load_vec(q_ld)))
        else:
            loop_carry = [tok0, tok1, phys0]
        for tile64, state in range(
            0,
            n_tiles,
            1,
            init=init_acc + loop_carry,
        ):
            t = Int32(tile64)
            if const_expr(decode_tr_pv):
                dec_tok1 = Int32(state[carry_off])
                dec_tok2 = Int32(state[carry_off + 1])
                dec_phys1 = Int32(state[carry_off + 2])
                dec_live = Int32(state[carry_off + 3]) != zero
                dec_kv = [
                    fx.Vector(state[carry_off + 4 + i])
                    for i in range_constexpr(2 * gather_rounds)
                ]
                dec_tok3 = load_index(t + Int32(3))
                dec_phys2 = load_page(dec_tok2)
                dec_safe1, dec_off1, dec_live1 = resolve(dec_tok1, t + one, dec_phys1)
                dec_kv1 = gather_decode_kv(dec_safe1, dec_off1)
                acc = tile_body(zero, zero, dec_live, state, dec_kv)
                carry = [
                    dec_tok2,
                    dec_tok3,
                    dec_phys2,
                    dec_live1.select(one, zero),
                ] + dec_kv1
            else:
                tok_cur = Int32(state[carry_off])
                tok_n1 = Int32(state[carry_off + 1])
                phys_cur = Int32(state[carry_off + 2])
                tok_n2 = load_index(t + Int32(2))
                phys_n1 = load_page(tok_n1)
                safe_phys, page_off_i, live = resolve(tok_cur, t, phys_cur)
                acc = tile_body(safe_phys, page_off_i, live, state)
                carry = [tok_n1, tok_n2, phys_n1]
            results = yield acc + carry

        m_final = Float32(results[out_chunks])
        l_final = Float32(results[out_chunks + 1])
        if const_expr(decode_tr_pv):
            # PV C now keeps one query head on lane_m and four contiguous D
            # rows in each VGPR vector. Store that fragment directly.
            if lane_m < Int32(group_size):
                head = kv_h * Int32(group_size) + lane_m
                has = l_final > Float32(0.0)
                for c in range_constexpr(out_chunks):
                    d_base = wave * Int32(head_dim // num_waves) + Int32(c * 16)
                    for i in range_constexpr(4):
                        d = d_base + lane_kg * Int32(4) + Int32(i)
                        value = has.select(
                            fx.Vector(results[c])[i] / l_final, Float32(0.0)
                        )
                        if n_splits == 1:
                            out[row, head, d] = value.to(BFloat16)
                        else:
                            partial_out[split, row, head, d] = value
        else:
            h0 = lane_kg * Int32(4)
            l4 = fx.Vector.from_elements(
                [
                    gpu.shuffle_idx(l_final, h0 + Int32(i), Int32(64))
                    for i in range_constexpr(4)
                ],
                Float32,
            )
            for i in range_constexpr(4):
                local_head = lane_kg * Int32(4) + Int32(i)
                if local_head < Int32(group_size):
                    head = kv_h * Int32(group_size) + local_head
                    den = l4[i]
                    has = den > Float32(0.0)
                    for c in range_constexpr(out_chunks):
                        d = wave * Int32(head_dim // num_waves) + Int32(c * 16) + lane_m
                        value = has.select(fx.Vector(results[c])[i] / den, Float32(0.0))
                        if n_splits == 1:
                            out[row, head, d] = value.to(BFloat16)
                        else:
                            partial_out[split, row, head, d] = value
        if n_splits > 1 and lane_kg == zero and lane_m < Int32(group_size):
            head = kv_h * Int32(group_size) + lane_m
            den = l_final
            has = den > Float32(0.0)
            # log(0) and -inf + log are poison under ninf. An empty split
            # stores -inf, and both operands of the log-sum are finite
            # on that path.
            lse_m = has.select(m_final, zero_f)
            lse_den = has.select(den, Float32(1.0))
            lse = has.select(
                lse_m + fxmath.log(lse_den) * Float32(LOG2E),
                neg_inf,
            )
            partial_lse[split, row, head] = lse

    merge_kernel = _build_merge_kernel(n_splits, head_dim)

    @flyc.jit
    def launch(
        q: fx.Tensor,
        k_cache: fx.Tensor,
        v_cache: fx.Tensor,
        indices: fx.Tensor,
        page_table: fx.Tensor,
        token_to_req: fx.Tensor,
        partial_out: fx.Tensor,
        partial_lse: fx.Tensor,
        out: fx.Tensor,
        n_sel: Int32,
        n_req: Int32,
        table_width: Int32,
        n_cache_blocks: Int32,
        softmax_scale_log2: Float32,
        rows: Int32,
        kv_heads: Int32,
        n_heads: Int32,
        stream: fx.Stream,
    ):
        split_kernel(
            q,
            k_cache,
            v_cache,
            indices,
            page_table,
            token_to_req,
            partial_out,
            partial_lse,
            out,
            n_sel,
            n_req,
            table_width,
            n_cache_blocks,
            softmax_scale_log2,
        ).launch(
            grid=(rows, kv_heads, n_splits),
            block=(block_threads, 1, 1),
            stream=stream,
        )
        if n_splits > 1:
            merge_kernel(partial_out, partial_lse, out).launch(
                grid=(rows, n_heads, head_dim // merge_slice),
                block=(64, 1, 1),
                stream=stream,
            )

    launch.compile_hints = {
        "fast_fp_math": True,
        "unsafe_fp_math": True,
        "llvm_options": {
            "amdgpu-kernarg-preload": AITER_FLYDSL_KERNARG_PRELOAD,
            "amdgpu-kernarg-preload-count": AITER_FLYDSL_KERNARG_PRELOAD_COUNT,
        },
    }
    return launch
