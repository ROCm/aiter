# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""FlyDSL sparse MLA forward for gfx950, 32 heads x 512 latent dims: a port of the HipKittens kernel of aiter PR #6743.

out[t, h] = softmax_k(q[t, h] . kv[idx[t, k]] * sm_scale) @ kv[idx[t, k]][:512], fp8 e4m3fn (OCP) q and kv, bf16
out. Scores and softmax are fp32. P enters the fp8 PV MFMA as fp8(P * 448) against a running max that every tile
moves to its block max, so the max key is exactly 448, as in the HipKittens kernel (the two kernels' outputs are
close, not bit-identical); the output is divided at the end by l, the fp32 sum of the same P * 448. Keys are taken
in the index row's order.

One 512-thread workgroup (8 waves) per CU, persistent: block b runs queries b, b + G, ... (G = min(T, CUs)), so
consecutive queries overlap on a CU. 128-key KV tiles are gathered straight into LDS (async buffer -> LDS DMA) and
double-buffered, the buffer parity running across queries. Per KV tile:

    loop-top barrier  the tile's DMAs landed: a vmcnt wait and a bare s_barrier (wait_kv_tile_raw,
                      wait_kv_tile_ahead). The wave's live-key ids and gather ids, its own LDS writes, are read
                      before it
    gather_kv_tile    the next tile's DMAs, 8 per wave. 64-bit path: DMAs 1-3 before qk_scores, 4-7 after it, DMA 0
                      two tiles ahead under the PV MFMAs. Buffer path: the slot-0 waves 0-3 also gather the keys of
                      waves 4-7 (two tiles ahead under their PV MFMAs; a query's tile 1 one tile ahead), so in the
                      main loop the slot-1 waves issue no KV DMA
    live_keys         which of the lane's keys are valid (compared in qk_scores, after the barrier)
    qk_scores         S^T = K Q^T: wave w scores keys 16w..16w+15 against all heads (8 MFMAs 16x16x128); the
                      accumulator starts at 0 for a live key and at MASKED for a masked key (its K row is zeros),
                      so no select follows
    exact_softmax     the tile's block max from every wave's per-head partials in LDS (buffer path: written after
                      the previous tile's QK of this tile, before the loop-top barrier; 64-bit path: after its QK,
                      then a barrier), alpha, P = fp8(448 exp2(S - m)) into LDS, l rescaled. A query's first tile
                      takes first_tile_softmax: block max through LDS and a barrier, nothing to rescale
    p_barrier         one barrier. On the 64-bit path's last tile the V^T transpose reads stay in flight across it
                      (lgkmcnt(14), not 0); everywhere else every LDS op is done first (lgkmcnt(0)), because the
                      DMAs two tiles ahead overwrite the buffer after PV
    pv_accumulate     O^T = alpha O^T + V^T P^T: wave w owns dims 64w..64w+63 (8 MFMAs, V^T read before the barrier)

Buffer path. Every wave scores tile kt + 1 (QK, 8 MFMAs) right after its PV of tile kt and carries S across the
loop-top barrier, so a tile's matrix work (PV + QK of the next tile) sits between the P barrier and the next loop
top, and the phase between the loop top and the P barrier holds only the V^T reads and the softmax. A slot-0 wave
issues its own 8 DMAs of tile kt + 1 after the loop-top barrier (sub-tile pairs 0, 1 first) and waits for them one
sub-tile at a time inside its QK of tile kt + 1; it issues all 8 of its partner's DMAs two tiles ahead under its PV
MFMAs and waits for them before the P barrier, which publishes them to the partner's QK of kt + 1.

The main loop is specialised at compile time: a query's first tile is peeled out of it (block-max softmax), and on
the buffer path the loop is unswitched per slot (two copies of the first tile + loop under a test of the wave's
slot, bodies from buf_tile(..., first_tile=, slot0=); 64-bit path: wide_tile(..., first_tile=)), so no tile tests
kt == 0 or the slot. The V^T reads go out before the softmax, except in the 64-bit path's last tile.

A query's last tile is peeled: it gathers the next query's first tile (its ids already in a 128-id LDS area), reads
the next q from the LDS Q region (DMA'd there a query ahead) after its QK, DMAs q two queries ahead after its
softmax barriers, and loads the next query's ids, written to the main id area after the last PV. Then
store_output: l across lanes and waves, O / l as bf16, staged through the tile buffer just read so each store
covers whole 128-byte lines.

Query order on the 64-bit path. A block takes queries b, b + G, b + 2G as above and claims later ones from a global
counter (query 3G + c), three queries ahead, because the blocks of a launch do not finish together: wave 4 claims
at a query's last tile (the id loads' waits cover the atomic), publishes the claim in an LDS word (two words, by
query parity) after the id writes, and every wave reads it at the next query's last tile. A block runs up to
DYN_EXTRA iterations past its static count; an iteration past n_tok does nothing. The counters sit after the zero
row, in a buffer the caller keeps per device and stream; the last block to finish resets them. The buffer path keeps
the static order.

Entry point: flydsl_sparse_mla_h32_fwd(q, kv, indices, sm_scale, out) in aiter/ops/flydsl/sparse_mla_h32.py, with
the call contract of that PR's hk_sparse_mla_fwd. Index rows of any length 1..2304 and int32 or int64 ids are
handled in the kernel: tail keys and ids outside [0, N) are masked, a row with no valid key gives zeros. Masked
keys load zeros, so nothing an unselected row holds (a NaN included) reaches the output.

Compile-time variants: wide (64-bit gather addresses, for pools with (N + 1) * row stride > 2**32 bytes) x idx64
(int64 ids) x short (topk <= 4 * THREADS: the ids are staged in 4 rounds instead of 5).
python -m aiter.aot.flydsl.sparse_mla_h32 builds all eight.
"""

import math
from types import SimpleNamespace

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import rocdl as _rdl
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T, as_ir_value

HEADS, DIM, BLOCK_K, MAX_TOPK = 32, 512, 128, 2304
WAVES, WAVE = 8, 64
THREADS = WAVES * WAVE
# a KV tile is four [128 keys, 128 dims] sub-tiles; one LDS DMA fills 8 keys of one sub-tile
SUB = 128
N_SUB = DIM // SUB
SUB_BYTES = BLOCK_K * SUB
TILE_BYTES = N_SUB * SUB_BYTES
KEYS_PER_WAVE = BLOCK_K // WAVES  # QK: wave w scores keys 16w..
DIMS_PER_WAVE = DIM // WAVES  # PV: wave w accumulates dims 64w..
O_PER_HT = DIMS_PER_WAVE // 4  # O^T values per lane and head tile: 4 dims x 4 dim tiles
DMA_KEYS = 8  # keys per LDS DMA instruction (64 lanes x 16 bytes)
# LDS DMAs a wave issues per KV tile: 2 key groups x 4 sub-tiles
WAVE_DMAS = (KEYS_PER_WAVE // DMA_KEYS) * N_SUB
IDX_SLOTS = 2560  # MAX_TOPK rounded up to whole staging rounds of THREADS
# P enters the PV MFMA as fp8(P * P_SCALE), the largest e4m3 value: every tile moves the running max to its block
# max, so the max key gets exactly P_SCALE
P_SCALE = 448.0
LOG2_P_SCALE = math.log2(P_SCALE)
MASKED = -1.0e30  # masked score: finite, since fast-math folds -inf compares
# running-max seed below any raw fp8 score (|q.k| <= 512 * 448^2)
M_SEED = -1073741824.0
# sm_scale * log2 e is clamped to SC_RANGE, which changes no output: at 1e-24 every weight is already uniform to fp32
# (|S| < 2^27), while a masked key still gets exp2(MASKED * sc) = 0; 3.4e38 is the fp32 maximum
SC_RANGE = (1e-24, 3.4e38)
UNIT_SCALE = 0x7F7F7F7F  # four E8M0 ones: the scaled MFMA at unit scale
F8 = fx.Float8E4M3FN
# 64-bit path: this many of tile kt + 2's DMAs are issued under tile kt's PV MFMAs, into the buffer its P barrier
# freed; the rest of a tile's DMAs go out a tile ahead (WIDE_AHEAD..3 before QK, 4..7 after)
WIDE_AHEAD = 1
# buffer path: partner DMAs a slot-0 wave issues two tiles ahead, under its PV MFMAs. All of them: the partner's QK
# of tile kt + 1 needs them at the P barrier of tile kt
PARTNER_DMAS = WAVE_DMAS
# buffer path: the sched_group_barrier plan of the slot-0 waves (index 1; the slot-1 waves, index 0, have none). It
# interleaves the V^T reads with the softmax: four LDS reads, then six VALU or transcendental instructions (mask
# 0x402), four times
VT_PLAN = (None, [(fx.rocdl.mask_dsrd, 4), (0x402, 6)] * 4)
# 64-bit path: iterations a block may run past its static query count (claimed queries)
DYN_EXTRA = 6
# cache policy of the 64-bit path's KV gather: non-temporal, its pool is too large to be re-read from L2/MALL
KV_CACHE_POLICY = 2


def _i32attr(v):
    """An i32 attribute: the aux (cache policy) operand of the raw LDS DMA intrinsics."""
    from flydsl._mlir import ir

    return ir.IntegerAttr.get(ir.IntegerType.get_signless(32), v)


def _void_type():
    """!llvm.void, the result type of the empty inline asm in pin()."""
    from flydsl._mlir import ir

    return ir.Type.parse("!llvm.void")


def pin(*vals):
    """Pin the point where vals are computed: an empty inline asm that takes them as register operands. It emits no
    instruction; as a side-effecting node, memory operations do not move across it either.
    """
    llvm.inline_asm(
        _void_type(),
        [as_ir_value(v) for v in vals],
        "",
        ",".join("v" * len(vals)),
        has_side_effects=True,
    )


def kv_swizzle():
    # the 16-byte chunk c of row r sits at chunk c ^ ((r >> 1) & 7): b128 reads of 16 rows hit 16 bank groups
    return fx.static(fx.SwizzleType.get(3, 4, 4))


def kv_row_swizzle():
    """(row, byte) -> LDS offset in a block of 128-byte rows under kv_swizzle."""
    return fx.make_composed_layout(
        kv_swizzle(), fx.make_layout((BLOCK_K, SUB), (SUB, 1))
    )


def lane_coords():
    W = SimpleNamespace()
    W.tid = fx.thread_idx.x
    # wave and lane split by hand: the wave id goes through readfirstlane, since in an SGPR it keeps LDS bases,
    # DMA M0 and the output descriptor scalar
    W.wave = fx.rocdl.readfirstlane(fx.Int32.ir_type, W.tid // WAVE)
    W.lane = W.tid % WAVE
    W.lane_row = W.lane % 16  # MFMA lane: row/column within a 16x16 tile
    return W


def make_mma(W):
    """One 16x16x128 fp8 MFMA per wave for both products, and the operand copies of this lane."""
    M = SimpleNamespace()
    atom = fx.make_mma_atom(fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, F8))
    M.mma = fx.make_tiled_mma(atom, fx.make_layout((1, 1, 1), (0, 0, 0)))
    M.thr = M.mma.thr_slice(W.lane)
    M.lds128 = fx.make_copy_atom(fx.UniversalCopy128b(), F8)
    M.k_copy = fx.make_tiled_copy_A(M.lds128, M.mma).get_slice(W.lane)
    M.p_copy = fx.make_tiled_copy_B(M.lds128, M.mma).get_slice(W.lane)
    M.tr_atom = fx.make_copy_atom(fx.rocdl.cdna4.LDSReadTrans(8, 64), F8)
    M.vt_copy = fx.make_tiled_copy_A(M.tr_atom, M.mma).get_slice(W.lane)
    M.pw_atom = fx.make_copy_atom(fx.UniversalCopy32b(), F8)
    M.pw_copy = fx.make_tiled_copy_C(M.pw_atom, M.mma).get_slice(W.lane)
    M.ids_atom = fx.make_copy_atom(fx.UniversalCopy128b(), fx.Int32)
    M.ids_copy = fx.make_tiled_copy_C(M.ids_atom, M.mma).get_slice(W.lane)
    M.st64 = fx.make_copy_atom(fx.UniversalCopy64b(), fx.BFloat16)
    M.ld128 = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    # non-temporal: the output is never re-read
    M.out16 = fx.make_copy_atom(fx.rocdl.BufferCopy128b(2), fx.BFloat16)
    return M


def make_views(W, smem):
    """LDS views; the per-query global views come from out_view and out_flat."""
    V = SimpleNamespace()
    swz = kv_swizzle()
    V.kv = smem.kv.ptr
    V.idx = smem.idx.ptr
    # the current query's ids, then (at IDX_SLOTS) the next query's first-tile ids
    V.ids = fx.make_view(V.idx, fx.make_layout(IDX_SLOTS + BLOCK_K, 1))
    # Q in LDS as four [32 heads, 128 dims] sub-tiles, swizzled like the KV sub-tiles; DMA'd a query ahead
    V.qs = smem.q.ptr
    # Q and K are read in the same permuted dim order: bits 0 and 1 of a 128-dim block's 16-byte chunk index swap
    # (chunk 4 c + 2 a + b is read from chunk 4 c + a + 2 b), which makes the K ds_read_b128 operand reads
    # conflict-free under gfx950's 16-lane b128 phases
    V.q_l = fx.make_composed_layout(
        swz,
        fx.make_layout(
            (HEADS, ((16, 2, 2, 2), N_SUB)), (SUB, ((1, 32, 16, 64), HEADS * SUB))
        ),
    )
    # K of this wave's keys: (key, (byte, sub-tile)); its 2 KB-aligned base commutes with the swizzle
    V.k_l = fx.make_composed_layout(
        swz,
        fx.make_layout(
            (KEYS_PER_WAVE, ((16, 2, 2, 2), N_SUB)), (SUB, ((1, 32, 16, 64), SUB_BYTES))
        ),
    )
    V.k_base = W.wave * (KEYS_PER_WAVE * SUB)
    # V^T of this wave's dims: (dim, k) in sub-tile wave // 2, half wave % 2. The PV contracts over k, a bit
    # permutation of the key: k = i + 8 r + 32 g (i < 8, r, g < 4) is key i + 8 g + 32 r, so the 32 keys of one
    # ds_read_b64_tr_b8 (fixed r) vary in key bits 0-4 and hit every 16-byte bank group of the swizzle at most
    # twice (in key order they would vary in bits 0-2 and 5-6: 4 rows per bank group). P is stored in k order to
    # match.
    V.vt_l = fx.make_composed_layout(
        swz,
        (W.wave % 2) * DIMS_PER_WAVE,
        fx.make_layout((DIMS_PER_WAVE, (8, 4, 4)), (1, (SUB, 32 * SUB, 8 * SUB))),
    )
    V.vt_base = (W.wave // 2) * SUB_BYTES
    # P as (head, k) rows of 128 bytes, swizzled like the KV sub-tiles, with the Q/K dim-chunk permutation on k:
    # k bits 4 and 5 swap, so the B-operand ds_read_b128 (lane group g reads chunks 2g, 2g+1) is conflict-free
    # like the K reads (in plain k order groups 0 and 1 would hit the same banks). V.pt: P^T of this wave's keys,
    # for the writes
    V.p = fx.make_view(
        smem.p.ptr,
        fx.make_composed_layout(
            swz, fx.make_layout((HEADS, (16, 2, 2, 2)), (BLOCK_K, (1, 32, 16, 64)))
        ),
    )
    # key 16 w + kl (kl = 8 h + i) sits at k = i + 32 (h + 2 (w % 2)) + 8 (w // 2), stored at k with bits 4, 5 swapped
    V.pt = fx.make_view(
        smem.p.ptr,
        fx.make_composed_layout(
            swz,
            # the wave's bits 0, 1, 2 at k offsets 64, 8, 32
            fx.get_scalar(fx.crd2idx(W.wave, fx.make_layout((2, 2, 2), (64, 8, 32)))),
            fx.make_layout(((8, 2), HEADS), ((1, 16), BLOCK_K)),
        ),
    )
    # per-wave partials of the head maxima and sums: (head, wave)
    V.xch = fx.make_view(smem.xch.ptr, fx.make_layout((HEADS, WAVES), (WAVES, 1)))
    return V


def out_flat(out_ptr, t):
    tok = fx.Int64(t) * (HEADS * DIM)
    return fx.rocdl.make_buffer_tensor(
        (out_ptr + tok).view(fx.make_layout(HEADS * DIM, 1))
    )


def out_view(W, out_ptr, t):
    # O^T: (dim of this wave, head)
    out_t = out_flat(out_ptr, t)
    return fx.make_view(
        fx.get_iter(out_t) + W.wave * DIMS_PER_WAVE,
        fx.make_layout((DIMS_PER_WAVE, HEADS), (1, DIM)),
    )


# ---- prologue
def dma_q(W, q_ptr, V, t):
    """Issue the async DMA of query t's q into the LDS Q region: wave w fills sub-tile w // 2, heads
    16 (w % 2) + 8 u + lane // 8 (u < 2), each lane one 16-byte chunk."""
    sub = W.wave // 2
    h0 = (W.wave % 2) * (HEADS // 2)
    slot = W.lane % 8
    swz_row = kv_row_swizzle()
    atom = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS128b(), F8)
    tok = fx.Int64(t) * (HEADS * DIM)
    q_buf = fx.get_iter(
        fx.rocdl.make_buffer_tensor(
            (q_ptr + tok).view(fx.make_layout(1, 1)),
            num_records_bytes=fx.Int64(HEADS * DIM),
        )
    )
    chunk16 = fx.make_layout(16, 1)
    for u in range_constexpr(HEADS // 2 // DMA_KEYS):
        head = h0 + u * DMA_KEYS + W.lane // 8
        # an LDS DMA writes lane i at base + 16 i: the LDS base is the same for the wave, and the swizzle (its own
        # inverse) moves to the source column
        col = fx.get_scalar(fx.crd2idx((head, slot * 16), swz_row)) - head * SUB
        dst = fx.make_view(
            V.qs + sub * (HEADS * SUB) + (h0 + u * DMA_KEYS) * SUB, chunk16
        )
        fx.copy(
            atom, fx.make_view(q_buf + (head * DIM + sub * SUB + col), chunk16), dst
        )
    fx.rocdl.asyncmark()


def read_q(M, V):
    """This query's q from the LDS Q region into the QK B-operand registers."""
    qlds = fx.make_view(V.qs, V.q_l)
    qf = M.thr.make_fragment_B(qlds)
    fx.copy(M.lds128, M.p_copy.partition_S(qlds), M.p_copy.retile(qf))
    return qf.load()


def id_pos(W, r):
    """The id this lane loads and stores in round r: wave w handles only keys 16 w .. 16 w + 15 of every tile, the
    keys it scores and gathers, so a wave reads its own LDS writes back with no barrier. The one exception is a
    slot-0 wave gathering its partner's keys on the buffer path (buf_tile), which reads after a barrier.
    """
    # (lane: key within the wave x tile within the round, wave, round) -> id position
    pos = fx.make_layout(
        ((16, 4), WAVES, IDX_SLOTS // THREADS),
        ((1, BLOCK_K), KEYS_PER_WAVE, 4 * BLOCK_K),
    )
    return fx.get_scalar(fx.crd2idx((W.lane, W.wave, r), pos))


def load_indices(W, idx_ptr, t, topk, rounds):
    """Raw ids [0, rounds * THREADS) of query t into registers (bounded: reads past topk return 0)."""
    row = (idx_ptr + fx.Int64(t) * fx.Int64(topk)).view(fx.make_layout(topk, 1))
    ids = fx.rocdl.make_buffer_tensor(row, max_size=False)
    return [ids[id_pos(W, r)] for r in range_constexpr(rounds)]


def write_indices(W, V, vals, base, topk, num_slots, IdxT):
    """The ids into LDS at base, -1 where masked: past topk, negative or >= num_slots."""
    for r in range_constexpr(len(vals)):
        i = id_pos(W, r)
        v = vals[r]
        live = (i < topk) & (v >= IdxT(0)) & (v < IdxT(num_slots))
        V.ids[base + i] = live.select(fx.Int32(v), fx.Int32(-1))


# ---- per KV tile
def gather_ids(W, V, id_base, kt, owner=None):
    """The two ids this lane gathers for tile kt (keys 16 w + 8 g + lane // 8) of wave w: its own, or its partner's
    (owner) on the buffer path. Kept as arithmetic, here and in gather_kv_tile: written as a crd2idx layout this
    map compiled to a slower kernel."""
    w = W.wave if owner is None else owner
    return [
        V.ids[id_base + kt * BLOCK_K + w * KEYS_PER_WAVE + g * DMA_KEYS + W.lane // 8]
        for g in range_constexpr(2)
    ]


def wait_kv_tile_raw(vm_waited=False):
    """The loop-top barrier without the LDS drain that fx.gpu.barrier() emits: the id reads issued before it (of
    the wave's own writes) stay in flight. Every LDS read of the buffer the next DMA overwrites, and of P and xch,
    was consumed before this point. vm_waited: the caller waited for the DMAs itself (buffer path: a slot-0 wave
    leaves its PARTNER_DMAS newest DMAs, its partner's keys two tiles ahead, in flight; a slot-1 wave waits
    vmcnt(0))."""
    fx.rocdl.sched_barrier(0)
    if const_expr(not vm_waited):
        fx.rocdl.wait_asyncmark(0)
    fx.rocdl.s_barrier()
    fx.rocdl.sched_barrier(0)


def wait_kv_tile_ahead():
    """The 64-bit path's loop-top barrier with the next tile's first WIDE_AHEAD DMAs still in flight: they were
    issued under the previous tile's PV, after all of this tile's, and nothing else touches vmcnt in the main loop,
    so vmcnt(WIDE_AHEAD) means this tile landed. At a query's first tile its DMAs were drained by the previous
    peeled tile's barrier (and the id loads' wait after it); query 0: by a wait before the query loop.
    """
    fx.rocdl.sched_barrier(0)
    fx.rocdl.s_waitcnt(vmcnt=WIDE_AHEAD)
    fx.rocdl.s_barrier()
    fx.rocdl.sched_barrier(0)


def gather_kv_tile(
    W,
    V,
    wide,
    kv_ptr,
    kv_stride,
    num_slots,
    zero_off,
    id_base,
    kt,
    buf,
    gids=None,
    part=None,
    owner=None,
    us=None,
):
    """Issue the async DMA of tile kt into LDS buffer buf: wave w fills keys 16 w .. 16 w + 15 of all four sub-tiles.
    Masked keys (id -1) load zeros, since P = 0 does not stop a NaN (0 * NaN): the 64-bit path reads the zero row
    at kv_ptr + zero_off; on the buffer path row -1 wraps to the top of the 32-bit offset range, past the pool, where
    the descriptor, bounded at the pool, returns zeros.
    gids: the ids, when the caller read them (else read here); owner: the wave whose keys are gathered (default:
    this wave); part (0 or 1) or us: which of the 8 DMAs to issue (default: all)."""
    # a wave fetches whole rows: keys 16 w + 8 g + .. (g < 2), all four sub-tiles back to back, so the four
    # 128-byte lines of a row reach the memory controller together instead of from four waves
    slot = W.lane % 8  # 16-byte LDS slot within the key's row
    swz_row = kv_row_swizzle()
    if not wide:
        pool = fx.Int64(num_slots) * fx.Int64(kv_stride)
        kv_buf = fx.get_iter(
            fx.rocdl.make_buffer_tensor(
                kv_ptr.view(fx.make_layout(1, 1)), num_records_bytes=pool
            )
        )
        rsrc = fx.rocdl.get_buffer_rsrc(kv_buf)
    if us is None:
        us = (
            range(WAVE_DMAS)
            if part is None
            else range(part * N_SUB, (part + 1) * N_SUB)
        )
    wave = W.wave if owner is None else owner
    for u in us:
        sub = u % N_SUB
        key0 = wave * KEYS_PER_WAVE + (u // N_SUB) * DMA_KEYS
        key = key0 + W.lane // 8
        slot_id = (
            V.ids[id_base + kt * BLOCK_K + key] if gids is None else gids[u // N_SUB]
        )
        # the swizzle is an involution: LDS slot s of row key holds the chunk whose swizzled position is s
        col = fx.get_scalar(fx.crd2idx((key, slot * 16), swz_row)) - key * SUB
        # a key group's four sub-tile DMAs share one address; the sub-tile's 128-byte step is the immediate offset,
        # which the LDS DMA adds to the LDS address too, so the LDS base passed is the slot's less that step
        dbase = V.kv + buf * TILE_BYTES + sub * SUB_BYTES + key0 * SUB - sub * SUB
        if wide:
            src = (
                kv_ptr
                + (slot_id < 0).select(
                    zero_off, fx.Int64(slot_id) * fx.Int64(kv_stride)
                )
                + col
            )
            # the raw intrinsic, for its aux operand: the 64-bit path's KV gather is read once and takes the
            # non-temporal cache policy, and the copy atom has no cache-policy state
            _rdl.global_load_async_lds(
                fx.to_llvm_ptr(src),
                fx.to_llvm_ptr(dbase),
                16,
                sub * SUB,
                aux=_i32attr(KV_CACHE_POLICY),
            )
        else:
            # the raw intrinsic, for its immediate offset operand (the sub-tile step above); the buffer path keeps
            # the default cache policy
            voff = slot_id * kv_stride + col
            _rdl.raw_ptr_buffer_load_async_lds(
                rsrc,
                fx.to_llvm_ptr(dbase),
                as_ir_value(fx.Int32(16)),
                as_ir_value(voff),
                as_ir_value(fx.Int32(0)),
                as_ir_value(fx.Int32(sub * SUB)),
                aux=_i32attr(0),
            )
    fx.rocdl.asyncmark()


def wait_kv_tile():
    fx.rocdl.wait_asyncmark(0)
    fx.gpu.barrier()


def qk_scores(M, V, buf, q_vals, live, waits=None):
    """S^T (16 keys of this wave x 32 heads) = K Q^T, one MFMA chain per head tile over the four 128-dim blocks. The
    accumulator starts at 0 for a live key and at MASKED for a masked one: a masked key's K row is zeros, so its
    score is exactly MASKED with no select after the MFMAs. The scores stay raw (the running max is subtracted in
    the softmax): an accumulator seeded with -m would round S to multiples of 128 after a fully masked first tile,
    where m is still M_SEED = -2^30.
    waits: the vmcnt to wait for before each sub-tile's K read (buffer path, slot 0)."""
    k = fx.make_view(V.kv + buf * TILE_BYTES + V.k_base, V.k_l)
    kf = M.thr.make_fragment_A(k)
    qf = M.thr.make_fragment_B(fx.make_view(V.qs, V.q_l))
    qf.store(q_vals)
    s = M.thr.make_fragment_C(V.pt)
    bias = [
        (live[i] >= 0).select(fx.Float32(0.0), fx.Float32(MASKED))
        for ht in range_constexpr(2)
        for i in range_constexpr(4)
    ]
    s.store(fx.Vector.from_elements(bias, fx.Float32))
    k_src, k_dst = M.k_copy.partition_S(k), M.k_copy.retile(kf)
    if waits is not None:
        # sub-tile ks's DMAs (both key groups) are waited for just before its K read, so the first MFMAs start
        # while the later sub-tiles land: wait/read ks, MFMAs of ks - 1
        for ks in range_constexpr(N_SUB + 1):
            if const_expr(ks < N_SUB):
                fx.rocdl.sched_barrier(0)
                fx.rocdl.s_waitcnt(vmcnt=waits[ks])
                fx.rocdl.sched_barrier(0)
                fx.copy(M.lds128, k_src[None, None, ks], k_dst[None, None, ks])
            if const_expr(ks > 0):
                fx.gemm(
                    M.mma,
                    s,
                    kf[None, None, ks - 1],
                    qf[None, None, ks - 1],
                    s,
                    scale_a=UNIT_SCALE,
                    scale_b=UNIT_SCALE,
                )
        return s.load()
    for ks in range_constexpr(N_SUB):
        fx.copy(M.lds128, k_src[None, None, ks], k_dst[None, None, ks])
        fx.gemm(
            M.mma,
            s,
            kf[None, None, ks],
            qf[None, None, ks],
            s,
            scale_a=UNIT_SCALE,
            scale_b=UNIT_SCALE,
        )
    return s.load()


def _swap(fn, a, b):
    """A permlane swap of two f32 values: the intrinsics take and return a raw {i32, i32} pair."""
    pair = fn(
        llvm.StructType.get_literal([T.i32, T.i32]),
        as_ir_value(a.bitcast(fx.Int32)),
        as_ir_value(b.bitcast(fx.Int32)),
        False,
        False,
    )
    return [
        fx.Int32(llvm.extractvalue(T.i32, pair, [i])).bitcast(fx.Float32)
        for i in range(2)
    ]


def head_max_scatter(m0, m1):
    """Max over a head's four lane groups for both head tiles at once, reduce-scattered: permlane32_swap pairs head
    tile 0's upper half with head tile 1's lower half, so lanes 0-31 end with tile 0, lanes 32-63 tile 1.
    """
    r = _swap(fx.rocdl.permlane32_swap, m0, m1)
    c = fx.max(r[0], r[1])
    r = _swap(fx.rocdl.permlane16_swap, c, c)
    return fx.max(r[0], r[1])


def head_sum_scatter(l0, l1):
    """Sum over a head's four lane groups for both head tiles, reduce-scattered like head_max_scatter."""
    r = _swap(fx.rocdl.permlane32_swap, l0, l1)
    c = r[0] + r[1]
    r = _swap(fx.rocdl.permlane16_swap, c, c)
    return r[0] + r[1]


def pack_fp8x4(p):
    # v_cvt_pk_fp8_f32 (OCP e4m3, round to nearest even) through the intrinsic: FlyDSL 0.5.0, the oldest version
    # this kernel builds with, has no typed f32 -> fp8 conversion that lowers
    # the first convert's untouched high half is overwritten by the second: no zero to materialise
    lo = fx.rocdl.cvt_pk_fp8_f32(
        fx.Int32.ir_type, p[0], p[1], llvm.UndefOp(T.i32).result, False
    )
    return fx.rocdl.cvt_pk_fp8_f32(fx.Int32.ir_type, p[2], p[3], lo, True)


def live_keys(W, M, V, kt):
    """Which of this lane's 4 score keys are valid; read before QK, so that QK's LDS waits cover it."""
    ids_view = fx.make_view(
        V.idx + kt * BLOCK_K + W.wave * KEYS_PER_WAVE,
        fx.make_layout((KEYS_PER_WAVE, HEADS), (1, 0)),
    )
    idf = fx.make_rmem_tensor(4, fx.Int32)
    fx.copy(M.ids_atom, M.ids_copy.partition_S(ids_view)[None, None, 0], idf)
    # compared in qk_scores, after the barrier the read stays in flight across
    return fx.Vector(idf.load())


def scores_max(s_vals):
    """The tile's scores (masked keys already hold MASKED, see qk_scores) per (head tile, key)."""
    s = fx.Vector(s_vals)  # (key i, head tile ht) at i + 4 ht
    return [[s[i + 4 * ht] for i in range_constexpr(4)] for ht in range_constexpr(2)]


def lane_max(sm):
    """This lane's max per head tile."""
    return [
        fx.max(fx.max(sm[ht][0], sm[ht][1]), fx.max(sm[ht][2], sm[ht][3]))
        for ht in range_constexpr(2)
    ]


def write_max_partials(W, V, sm):
    """This wave's per-head max of a tile's S into xch, for exact_softmax after the next barrier."""
    m_w = lane_max(sm)
    # the head this lane holds after head_max_scatter: lanes 0-31 head tile 0, lanes 32-63 head tile 1
    V.xch[(W.lane // 32) * 16 + W.lane_row, W.wave] = head_max_scatter(m_w[0], m_w[1])


def block_max(mx):
    """The max over the waves' partials of one head."""
    m_b = mx[0]
    for i in range_constexpr(1, WAVES):
        m_b = fx.max(m_b, mx[i])
    return m_b


def first_tile_softmax(W, M, V, sm, sc):
    """A query's first tile, in the main loop or as a one-tile query's only tile: block max across the waves (LDS), P
    on it, l = its sum (O^T and l start at 0: nothing to rescale); the max leaves M_SEED here unless every key is
    masked."""
    write_max_partials(W, V, sm)
    fx.gpu.barrier()
    m_new, l_new, p8 = [], [], []
    for ht in range_constexpr(2):
        m_n = fx.max(
            fx.Float32(M_SEED),
            block_max(fx.Vector(V.xch[ht * 16 + W.lane_row, None].load())),
        )
        p = [
            fx.math.exp2((sm[ht][i] - m_n) * sc + LOG2_P_SCALE)
            for i in range_constexpr(4)
        ]
        l_new.append((p[0] + p[1]) + (p[2] + p[3]))
        p8.append(pack_fp8x4(p))
        m_new.append(m_n)
    write_p(M, V, p8)
    return m_new[0], m_new[1], l_new[0], l_new[1]


def write_p(M, V, p8):
    pw = fx.make_rmem_tensor(fx.make_layout((4, 1, 2), (1, 4, 4)), F8)
    pw.store(fx.Vector.from_elements(p8, fx.Int32).bitcast(F8))
    fx.copy(M.pw_atom, pw, M.pw_copy.partition_D(V.pt))


def read_max_partials(W, V):
    """Every wave's partials of this lane's two heads. Issued before the V^T reads, so that they do not queue behind
    them, except in the 64-bit main loop (after its barrier)."""
    return [
        fx.Vector(V.xch[ht * 16 + W.lane_row, None].load()) for ht in range_constexpr(2)
    ]


def exact_softmax(M, V, mxs, sm, m_run, l_run, sc):
    """Online softmax: the running max moves to the tile's block max, from every wave's write_max_partials before a
    barrier (mxs: read_max_partials); alpha, P = fp8(448 exp2(S - m)) into LDS, l rescaled; O^T takes alpha in
    rescale_o."""
    alpha, m_new, l_new, p8 = [], [], [], []
    for ht in range_constexpr(2):
        m_n = fx.max(m_run[ht], block_max(mxs[ht]))
        a = fx.math.exp2((m_run[ht] - m_n) * sc)
        # S - m first, so the max key gets exactly 448 at any m sc
        p = [
            fx.math.exp2((sm[ht][i] - m_n) * sc + LOG2_P_SCALE)
            for i in range_constexpr(4)
        ]
        l_new.append(l_run[ht] * a + ((p[0] + p[1]) + (p[2] + p[3])))
        p8.append(pack_fp8x4(p))
        alpha.append(a)
        m_new.append(m_n)
    write_p(M, V, p8)
    # The l sums stay here, in the VALU-only softmax phase: left to sink, they become the first VALU of the PV
    # phase, where packed f32 adds wait behind the other wave's MFMAs. The pin also sits between the P writes above
    # and the V^T reads the 64-bit path's last tile issues next, an order p_barrier's lgkmcnt(14) counts on:
    # without it (and without the sched_barrier at that read) outputs on the 64-bit path differ between calls
    pin(l_new[0], l_new[1])
    return m_new[0], m_new[1], l_new[0], l_new[1], alpha[0], alpha[1]


def rescale_o(o_vals, alpha):
    o = fx.Vector(o_vals)
    return fx.Vector.from_elements(
        [o[j] * alpha[j // O_PER_HT] for j in range_constexpr(2 * O_PER_HT)], fx.Float32
    )


def p_barrier(lgkm=14):
    """The P barrier. Default: without the full LDS drain fx.gpu.barrier() emits. Issued after the P writes, the 16
    V^T transpose reads stay in flight across it: LDS ops complete in order, so lgkmcnt <= 14 means the two writes
    (and the first reads) are done; the caller keeps the writes ahead of the reads. lgkm 0: every LDS op done.
    """
    fx.rocdl.sched_barrier(0)
    fx.rocdl.s_waitcnt(lgkmcnt=lgkm)
    fx.rocdl.s_barrier()
    fx.rocdl.sched_barrier(0)


def read_vt(M, V, buf):
    """V^T of this wave's dims (LDS transpose reads). Issued before the softmax, so that PV does not wait on them,
    except in the 64-bit path's last tile (see p_barrier)."""
    vt = fx.make_view(V.kv + buf * TILE_BYTES + V.vt_base, V.vt_l)
    vf = M.thr.make_fragment_A(vt)
    fx.copy(M.tr_atom, M.vt_copy.partition_S(vt), M.vt_copy.retile(vf))
    return vf.load()


def read_p(M, V):
    pf = M.thr.make_fragment_B(V.p)
    fx.copy(M.lds128, M.p_copy.partition_S(V.p), M.p_copy.retile(pf))
    return pf.load()


def pv_accumulate(M, V, outv, buf, o_vals, vt_vals, p_vals):
    """O^T (64 dims of this wave x 32 heads) += V^T P^T over the tile's 128 keys."""
    o = fx.Vector(o_vals)  # (dim i, dim tile, head tile ht) at i + 4 dt + 16 ht
    vf = M.thr.make_fragment_A(
        fx.make_view(V.kv + buf * TILE_BYTES + V.vt_base, V.vt_l)
    )
    vf.store(vt_vals)
    pf = M.thr.make_fragment_B(V.p)
    pf.store(p_vals)
    of = M.thr.make_fragment_C(outv)
    of.store(o)
    # head tile 0 against all four dim tiles first: the first four MFMAs need only the first two of the four P
    # reads, which all eight waves issue together right after the P barrier (32 KB of LDS reads in one burst)
    fx.gemm(
        M.mma,
        of,
        vf,
        pf,
        of,
        scale_a=UNIT_SCALE,
        scale_b=UNIT_SCALE,
        traversal_order="mnk",
    )
    return of.load()


# ---- epilogue
def write_l_partials(W, V, l0, l1):
    V.xch[(W.lane // 32) * 16 + W.lane_row, W.wave] = head_sum_scatter(l0, l1)


def store_output(W, M, V, outv_flat, buf, l_run, o_vals):
    """l (of P * 448) across the head's lanes and the waves, O^T / l as bf16; no valid key gives 0. The l partials go
    to xch after the P barrier (on the buffer path xch holds the last tile's max partials until then).
    """
    write_l_partials(W, V, l_run[0], l_run[1])
    fx.gpu.barrier()
    inv = []
    for ht in range_constexpr(2):
        lx = fx.Vector(V.xch[ht * 16 + W.lane_row, None].load())
        l_t = lx[0]
        for i in range_constexpr(1, WAVES):
            l_t = l_t + lx[i]
        inv.append((l_t > 0.0).select(1.0 / l_t, fx.Float32(0.0)))
    o = fx.Vector(o_vals)
    ob = fx.Vector.from_elements(
        [
            (o[j] * inv[j // O_PER_HT]).to(fx.BFloat16)
            for j in range_constexpr(2 * O_PER_HT)
        ],
        fx.BFloat16,
    )
    # O^T through this wave's 4 KB of the KV buffer just read (every wave is past its PV: the l barrier above), as
    # [head][64 dims] rows with 16-byte chunk c at c ^ (head & 7), so each store covers 8 whole 128-byte lines
    stg = (
        fx.recast_iter(fx.BFloat16, V.kv)
        + buf * (TILE_BYTES // 2)
        + W.wave * (HEADS * DIMS_PER_WAVE)
    )
    g = W.lane // 16
    for ht in range_constexpr(2):
        head = W.lane_row + 16 * ht
        for dt in range_constexpr(4):
            c = g // 2 + 2 * dt
            # the 8-byte halves of a chunk swap in heads with bit 3 set: the 16-lane ds_write_b64 phases are
            # conflict-free; the reader swaps them back (row // 8 is static). Arithmetic rather than one swizzle
            # layout for both sides: the half swap comes on top of the chunk XOR, and the reader undoes it in
            # registers
            off = (
                head * DIMS_PER_WAVE
                + (c ^ (head % 8)) * 8
                + ((g % 2) ^ ((head // 8) % 2)) * 4
            )
            r4 = fx.make_rmem_tensor(4, fx.BFloat16)
            r4.store(
                fx.Vector.from_elements(
                    [ob[i + 4 * dt + 16 * ht] for i in range_constexpr(4)], fx.BFloat16
                )
            )
            fx.copy(M.st64, r4, fx.make_view(stg + off, fx.make_layout(4, 1)))
    out_it = fx.get_iter(outv_flat)
    for r in range_constexpr(HEADS // 8):
        row = r * 8 + W.lane // 8
        c = W.lane % 8
        r8 = fx.make_rmem_tensor(8, fx.BFloat16)
        fx.copy(
            M.ld128,
            fx.make_view(
                stg + row * DIMS_PER_WAVE + (c ^ (row % 8)) * 8, fx.make_layout(8, 1)
            ),
            r8,
        )
        if const_expr(r % 2 == 1):
            v8 = fx.Vector(r8.load())
            r8.store(
                fx.Vector.from_elements(
                    [v8[(i + 4) % 8] for i in range_constexpr(8)], fx.BFloat16
                )
            )
        fx.copy(
            M.out16,
            r8,
            fx.make_view(
                out_it + (row * DIM + W.wave * DIMS_PER_WAVE + c * 8),
                fx.make_layout(8, 1),
            ),
        )


def variant_name(wide: bool, idx64: bool, short: bool) -> str:
    """The name the variant's kernel compiles under."""
    return f"sparse_mla_h32_fp8_{'wide' if wide else 'buf'}_{'i64' if idx64 else 'i32'}{'_s' if short else ''}"


def build(wide: bool, idx64: bool, short: bool = False):
    """The launcher of one compile-time variant. short: topk <= 4 * THREADS, so the id staging needs only 4 of its
    5 rounds: the 5th round's loads and stores (all masked) are not emitted."""
    IdxT = fx.Int64 if idx64 else fx.Int32
    id_rounds = 4 if short else IDX_SLOTS // THREADS

    # 163,344 of gfx950's 163,840 LDS bytes: two KV tile buffers of 64 KiB, P, the ids, Q, the max and sum partials,
    # the claim words
    @fx.struct
    class Smem:
        kv: fx.Array[F8, 2 * TILE_BYTES, 16]
        p: fx.Array[F8, HEADS * BLOCK_K, 16]
        idx: fx.Array[fx.Int32, IDX_SLOTS + BLOCK_K, 16]
        q: fx.Array[F8, HEADS * DIM, 16]
        xch: fx.Array[fx.Float32, HEADS * WAVES, 16]
        # the claimed-query words of the 64-bit path are the int32 at bytes 8 and 12; bytes 0-7 are unused
        claims: fx.Array[fx.Int8, 16, 16]

    @flyc.kernel(
        name=variant_name(wide, idx64, short), known_block_size=[THREADS, 1, 1]
    )
    def sparse_mla_h32_fp8_kernel(
        q_ptr: fx.Pointer,
        kv_ptr: fx.Pointer,
        idx_ptr: fx.Pointer,
        out_ptr: fx.Pointer,
        n_tok: fx.Int32,
        topk: fx.Int32,
        kv_stride: fx.Int32,
        num_slots: fx.Int32,
        sc: fx.Float32,
        zero_off: fx.Int64,
    ):
        W = lane_coords()
        M = make_mma(W)
        G = fx.grid_dim.x
        bid = fx.block_idx.x
        # XCD-contiguous order for 8 XCDs: block bid sits on XCD bid % 8; give each XCD a contiguous run of each
        # round's queries. A bijection for any grid, so another XCD count changes the order only
        b = (G % 8 == 0).select((bid % 8) * (G // 8) + bid // 8, bid)
        smem = fx.SharedAllocator().allocate(Smem).peek()
        V = make_views(W, smem)

        def gather(id_base, kt, buf, gids=None, part=None, owner=None, us=None):
            """gather_kv_tile on this launch's pool."""
            gather_kv_tile(
                W,
                V,
                wide,
                kv_ptr,
                kv_stride,
                num_slots,
                zero_off,
                id_base,
                kt,
                buf,
                gids,
                part,
                owner,
                us,
            )

        n_kt = (topk + (BLOCK_K - 1)) // BLOCK_K
        # persistent: block b runs queries b, b + G, ...
        nq = (n_tok - 1 - b) // G + 1
        last = n_tok - 1

        # prologue: ids of query b, first-tile ids of the next one, q of b through the LDS Q region
        # first: the first gather waits on these
        ids0 = load_indices(W, idx_ptr, b, topk, id_rounds)
        ids1 = load_indices(W, idx_ptr, fx.min(b + G, last), topk, 1)
        dma_q(W, q_ptr, V, b)
        write_indices(W, V, ids0, 0, topk, num_slots, IdxT)
        gather(fx.Int32(0), fx.Int32(0), fx.Int32(0))
        if W.lane < 16:
            write_indices(W, V, ids1, IDX_SLOTS, topk, num_slots, IdxT)
        wait_kv_tile()  # q of b and tile 0 landed
        q0 = read_q(M, V)
        fx.gpu.barrier()  # every wave holds q of b: the region takes the next query's
        dma_q(W, q_ptr, V, fx.min(b + G, last))
        # Tile 0 is drained above, so only the next q is in flight. The first tile's waits (buffer path:
        # vmcnt(PARTNER_DMAS) and the P-barrier wait on slot 0, vmcnt(0) on slot 1; 64-bit path: the newer tile-1
        # DMAs) drain it a full query before the last tile's read_q. Only a one-tile query reaches that read_q with
        # no such wait in between.
        if n_kt == fx.Int32(1):
            fx.rocdl.s_waitcnt(vmcnt=0)
        ov = out_view(W, out_ptr, b)
        o0 = M.thr.make_fragment_C(ov)
        o0.fill(0.0)
        o_zero = o0.load()
        sz = M.thr.make_fragment_C(V.pt)
        sz.fill(0.0)
        # buffer path: the carried S of a query with one tile, and the loops' initial S
        s_zero = sz.load()

        def zero_state(*carried):
            """Typed placeholders for what a traced `if` or loop yields: m and l of both head tiles, then carried."""
            return [fx.Float32(0.0) for _ in range_constexpr(4)] + list(carried)

        def buf_tile(kt, state, kb, outv, n_kt, q_vals, *, first_tile, slot0):
            """One buffer-path main-loop tile. first_tile and slot0 are compile-time flags: first_tile, a query's
            first tile (kt == 0); slot0, the slot-0 waves 0-3, which gather their partner's keys.
            Every wave scores tile kt + 1 (QK) right after its PV of tile kt and carries S in state[5] (a query's
            first tile also scores itself first), so the phase between the loop-top and P barriers holds only the
            V^T reads and the softmax, and the matrix work sits in one phase: PV + QK. A slot-0 wave issues its
            own 8 DMAs of tile kt + 1 after the loop-top barrier (sub-tiles 0, 1 first, then 2, 3 after the V^T
            reads) and waits for them one sub-tile at a time inside its QK of kt + 1 (vmcnt(14/12/10/8), the
            partner's 8 of tile kt + 2 being newer); its partner's 8 go two tiles ahead under its PV MFMAs and
            are waited for (vmcnt(8)) before the P barrier that publishes them to the partner's QK of kt + 1.
            """
            m_run = [state[0], state[1]]
            l_run = [state[2], state[3]]
            buf = (kb + kt) & 1
            if const_expr(first_tile):
                live = live_keys(W, M, V, kt)
            live_n = live_keys(W, M, V, kt + 1)
            partner = W.wave + WAVES // 2
            if const_expr(slot0):
                gids = gather_ids(W, V, fx.Int32(0), kt + 1)
            fx.rocdl.sched_barrier(0)
            if const_expr(slot0):
                fx.rocdl.s_waitcnt(vmcnt=PARTNER_DMAS)
            else:
                fx.rocdl.s_waitcnt(vmcnt=0)
            wait_kv_tile_raw(vm_waited=True)
            if const_expr(slot0):
                # partner ids (wave w + 4's LDS writes) only after a barrier
                in_q = kt + 2 < n_kt
                gids_p = gather_ids(
                    W,
                    V,
                    in_q.select(fx.Int32(0), fx.Int32(IDX_SLOTS)),
                    in_q.select(kt + 2, fx.Int32(0)),
                    partner,
                )
                if const_expr(first_tile):
                    # tile 1's partner DMAs first: the P barrier waits for them, the own ones below stay in flight
                    gids_pb = gather_ids(W, V, fx.Int32(0), kt + 1, partner)
                    gather(fx.Int32(0), kt + 1, 1 - buf, gids_pb, owner=partner)
                gather(fx.Int32(0), kt + 1, 1 - buf, gids, us=[0, 4, 1, 5])
            if const_expr(first_tile):
                s = qk_scores(M, V, buf, q_vals, live)
            else:
                s = state[5]
                mxs = read_max_partials(W, V)
            # V^T read before the softmax (as on the 64-bit path); p_barrier(0) drains them
            vt_vals = read_vt(M, V, buf)
            if const_expr(slot0):
                gather(fx.Int32(0), kt + 1, 1 - buf, gids, us=[2, 6, 3, 7])
            sm = scores_max(s)
            o_cur = fx.Vector(state[4])
            if const_expr(first_tile):
                m0, m1, l0, l1 = first_tile_softmax(W, M, V, sm, sc)
            else:
                # the block max of this tile's scores: every wave wrote its partials before the loop-top barrier
                m0, m1, l0, l1, a0, a1 = exact_softmax(M, V, mxs, sm, m_run, l_run, sc)
                plan = VT_PLAN[1 if slot0 else 0]
                if const_expr(plan is not None):
                    # V^T reads interleaved with the softmax VALU (in-order issue: a ds_read stalled on a full
                    # LDS queue does not hold the exps back)
                    for mask, n in plan:
                        fx.rocdl.sched_group_barrier(mask, n, 0)
            if const_expr(slot0):
                fx.rocdl.sched_barrier(0)
                # the partner's keys of tile kt + 1 landed (the wave's own DMAs of that tile may be in flight): it
                # scores them after its PV
                fx.rocdl.s_waitcnt(vmcnt=WAVE_DMAS)
            # every V^T read of this buffer done: tile kt + 2's partner DMAs overwrite it under the PV
            p_barrier(0)
            p_cur = read_p(M, V)
            if const_expr(not first_tile):
                # after the barrier: under the P reads
                o_cur = rescale_o(o_cur, [a0, a1])
            o_vals = pv_accumulate(M, V, outv, buf, o_cur, vt_vals, p_cur)
            if const_expr(slot0):
                # the partner DMAs interleaved 1:1 with the PV MFMAs
                gather(
                    fx.Int32(0),
                    fx.Int32(0),
                    buf,
                    gids_p,
                    owner=partner,
                    us=range(PARTNER_DMAS),
                )
                for _i in range_constexpr(PARTNER_DMAS):
                    fx.rocdl.sched_mfma(1)
                    fx.rocdl.sched_vmem(1)
            fx.rocdl.sched_barrier(0)
            # QK of tile kt + 1 (raw S); a slot-0 wave waits for its own DMAs of tile kt + 1 (8, older than the
            # partner's 8 above) one sub-tile at a time
            own_waits = (
                [PARTNER_DMAS + 6, PARTNER_DMAS + 4, PARTNER_DMAS + 2, PARTNER_DMAS]
                if slot0
                else None
            )
            s_n = qk_scores(M, V, 1 - buf, q_vals, live_n, own_waits)
            fx.rocdl.sched_barrier(0)
            # tile kt + 1's max partials, landed before the loop-top barrier (which waits for no LDS op); every
            # wave's xch reads of this tile were done by the P barrier
            write_max_partials(W, V, scores_max(s_n))
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.rocdl.sched_barrier(0)
            return [m0, m1, l0, l1, o_vals, s_n]

        def wide_tile(kt, state, kb, outv, n_kt, q_vals, *, first_tile):
            """One 64-bit-path main-loop tile. first_tile: a query's first tile (kt == 0), at compile time."""
            m_run = [state[0], state[1]]
            l_run = [state[2], state[3]]
            buf = (kb + kt) & 1
            live = live_keys(W, M, V, kt)
            gids = gather_ids(W, V, fx.Int32(0), kt + 1)
            wait_kv_tile_ahead()
            if const_expr(first_tile):
                # DMAs 0..WIDE_AHEAD-1 of tile 1: tile 1's ids exist only from the query's start
                gather(fx.Int32(0), kt + 1, 1 - buf, gids, us=range(WIDE_AHEAD))
            gather(fx.Int32(0), kt + 1, 1 - buf, gids, us=range(WIDE_AHEAD, 4))
            s = qk_scores(M, V, buf, q_vals, live)
            gather(fx.Int32(0), kt + 1, 1 - buf, gids, part=1)
            # before the softmax, done by the full P barrier
            vt_vals = read_vt(M, V, buf)
            sm = scores_max(s)
            o_cur = fx.Vector(state[4])
            if const_expr(first_tile):
                m0, m1, l0, l1 = first_tile_softmax(W, M, V, sm, sc)
            else:
                write_max_partials(W, V, sm)
                fx.gpu.barrier()
                m0, m1, l0, l1, a0, a1 = exact_softmax(
                    M, V, read_max_partials(W, V), sm, m_run, l_run, sc
                )
            # every LDS op done, the V^T reads issued before the softmax too: after this barrier no wave reads the
            # tile's buffer, and the DMA two tiles ahead may refill it
            p_barrier(0)
            p_cur = read_p(M, V)
            if const_expr(not first_tile):
                o_cur = rescale_o(o_cur, [a0, a1])
            o_vals = pv_accumulate(M, V, outv, buf, o_cur, vt_vals, p_cur)
            # the first DMAs two tiles ahead, into this tile's buffer, under the PV MFMAs: tile kt + 2, or at
            # kt = n_kt - 2 the next query's tile 0 (ids at IDX_SLOTS; for the last query a harmless re-gather)
            ahead = kt + 2 < n_kt
            id_base2 = ahead.select(fx.Int32(0), fx.Int32(IDX_SLOTS))
            kt2 = ahead.select(kt + 2, fx.Int32(0))
            gids2 = gather_ids(W, V, id_base2, kt2)
            gather(id_base2, kt2, buf, gids2, us=range(WIDE_AHEAD))
            return [m0, m1, l0, l1, o_vals]

        def buf_tiles(slot0, kb, outv, q_vals):
            """A query's tiles but the last on the buffer path, for one slot (a compile-time flag): the first tile
            peeled (n_kt > 1), then the main loop."""
            f0, f1, f2, f3, f4, f5 = zero_state(o_zero, s_zero)
            if n_kt > fx.Int32(1):
                f0, f1, f2, f3, f4, f5 = buf_tile(
                    fx.Int32(0),
                    [f0, f1, f2, f3, f4, f5],
                    kb,
                    outv,
                    n_kt,
                    q_vals,
                    first_tile=True,
                    slot0=slot0,
                )
            for kt, st in range(
                fx.Int32(1), n_kt - 1, fx.Int32(1), init=[f0, f1, f2, f3, f4, f5]
            ):
                res = yield buf_tile(
                    fx.Int32(kt),
                    st,
                    kb,
                    outv,
                    n_kt,
                    q_vals,
                    first_tile=False,
                    slot0=slot0,
                )
            return res

        def query_body(j, q_vals, t, t_n1):
            kb = (j * n_kt) & 1  # & 1: a signed % 2 would add a sign fix-up
            outv = out_view(W, out_ptr, t)
            # typed placeholders for the traced `if`s below, which yield these (m: the first tile's softmax ignores
            # m_run)
            rm0, rm1, rl0, rl1, ro = zero_state(o_zero)
            if const_expr(wide):
                # the first tile peeled (n_kt > 1): the loop body tests no kt == 0
                fw0, fw1, fw2, fw3, fw4 = zero_state(o_zero)
                if n_kt > fx.Int32(1):
                    fw0, fw1, fw2, fw3, fw4 = wide_tile(
                        fx.Int32(0),
                        [fw0, fw1, fw2, fw3, fw4],
                        kb,
                        outv,
                        n_kt,
                        q_vals,
                        first_tile=True,
                    )
                for kt_w, st_w in range(
                    fx.Int32(1), n_kt - 1, fx.Int32(1), init=[fw0, fw1, fw2, fw3, fw4]
                ):
                    res_w = yield wide_tile(
                        fx.Int32(kt_w), st_w, kb, outv, n_kt, q_vals, first_tile=False
                    )
                rm0, rm1, rl0, rl1, ro = res_w
            else:
                # one compile-time body per slot, chosen by a runtime test of the wave. Both arms issue the same
                # sequence of barriers, so the waves stay in step
                rs = s_zero  # typed, for the traced `if` below
                if W.wave < fx.Int32(WAVES // 2):
                    rm0, rm1, rl0, rl1, ro, rs = buf_tiles(True, kb, outv, q_vals)
                else:
                    rm0, rm1, rl0, rl1, ro, rs = buf_tiles(False, kb, outv, q_vals)

            # the last tile, peeled: it issues the next query's first tile and takes its q from LDS
            kt = n_kt - 1
            m_run = [rm0, rm1]
            l_run = [rl0, rl1]
            buf = (kb + kt) & 1
            live = live_keys(W, M, V, kt)
            gids = gather_ids(W, V, fx.Int32(IDX_SLOTS), fx.Int32(0))
            in_slot0 = W.wave < fx.Int32(WAVES // 2)
            if const_expr(wide):
                wait_kv_tile_raw()
            else:
                fx.rocdl.sched_barrier(0)
                if in_slot0:
                    fx.rocdl.s_waitcnt(vmcnt=PARTNER_DMAS)
                else:
                    fx.rocdl.s_waitcnt(vmcnt=0)
                wait_kv_tile_raw(vm_waited=True)
            if const_expr(not wide):
                # before read_q and read_vt (a one-tile query does not use them)
                mxs = read_max_partials(W, V)
            # a slot-1 wave's keys of the next query's first tile came from its partner (2 ahead) unless the query
            # had one tile (no main loop)
            own = (t_n1 < n_tok) & (in_slot0 | (n_kt == fx.Int32(1)) | fx.Boolean(wide))
            if const_expr(dynamic):
                # the query two ahead: static for the first query, then wave 4's claim of a query ago; and wave
                # 4's claim of the query three ahead
                t_n2 = (j == fx.Int32(0)).select(
                    b + 2 * G,
                    fx.rocdl.readfirstlane(fx.Int32.ir_type, claim_word[j & 1]),
                )
                claim = n_tok  # typed, for the traced `if` below: no claim
                if (W.tid == fx.Int32(4 * WAVE)) & (j + 3 < nq_max):
                    claim = 3 * G + fx.llvm.atomic_add(claim_ctr, fx.Int32(1))
            else:
                t_n2 = t + 2 * G
            if const_expr(wide):
                # the next query's DMAs 0..WIDE_AHEAD-1 went out at the last main-loop tile, unless there was none
                if (t_n1 < n_tok) & (n_kt == fx.Int32(1)):
                    gather(
                        fx.Int32(IDX_SLOTS),
                        fx.Int32(0),
                        1 - buf,
                        gids,
                        us=range(WIDE_AHEAD),
                    )
                if t_n1 < n_tok:
                    gather(
                        fx.Int32(IDX_SLOTS),
                        fx.Int32(0),
                        1 - buf,
                        gids,
                        us=range(WIDE_AHEAD, 4),
                    )
            elif own:
                gather(fx.Int32(IDX_SLOTS), fx.Int32(0), 1 - buf, gids, part=0)
            if const_expr(wide):
                s = qk_scores(M, V, buf, q_vals, live)
            else:
                # every wave scored this tile after the previous tile's PV (n_kt > 1)
                s = rs
                if n_kt == fx.Int32(1):
                    s = qk_scores(M, V, buf, q_vals, live)
            if own:
                gather(fx.Int32(IDX_SLOTS), fx.Int32(0), 1 - buf, gids, part=1)
            q_next = read_q(M, V)
            if const_expr(not wide):
                # before the softmax (as in buf_tile): the P barrier drains them
                vt_vals = read_vt(M, V, buf)
            sm = scores_max(s)
            # the traced `if` below yields l and alpha: they need a typed value before it
            l0, l1 = l_run[0], l_run[1]
            a0, a1 = fx.Float32(1.0), fx.Float32(1.0)
            # the query's only tile is its first: m_run is the 0 seed, not a max
            if n_kt == fx.Int32(1):
                _, _, l0, l1 = first_tile_softmax(W, M, V, sm, sc)
            else:
                if const_expr(wide):
                    write_max_partials(W, V, sm)
                    fx.gpu.barrier()
                    _, _, l0, l1, a0, a1 = exact_softmax(
                        M, V, read_max_partials(W, V), sm, m_run, l_run, sc
                    )
                else:
                    # the partials of this tile went out before the loop-top barrier (buf_tile)
                    _, _, l0, l1, a0, a1 = exact_softmax(
                        M, V, mxs, sm, m_run, l_run, sc
                    )
            # read_q's LDS reads precede the P writes, so they too are done before dma_q reuses the Q region. Buffer
            # path: every LDS op is drained (lgkmcnt(0)), so after the barrier no wave reads this tile's buffer;
            # store_output stages through it after its own barrier
            if const_expr(wide):
                # the P writes above stay ahead of the V^T reads: lgkmcnt(14) counts on it
                fx.rocdl.sched_barrier(0)
                vt_vals = read_vt(M, V, buf)
                p_barrier()
            else:
                p_barrier(0)
            p_cur = read_p(M, V)
            o_cur = rescale_o(ro, [a0, a1])
            l_run = [l0, l1]
            # past the softmax barrier: every wave read its q, its ids and the first-tile ids
            if t_n2 < n_tok:  # no LDS DMA left in flight at the end
                dma_q(W, q_ptr, V, t_n2)
            ids_n = load_indices(W, idx_ptr, fx.min(t_n1, last), topk, id_rounds)
            ids_nn = load_indices(W, idx_ptr, fx.min(t_n2, last), topk, 1)
            o_vals = pv_accumulate(M, V, outv, buf, o_cur, vt_vals, p_cur)
            store_output(W, M, V, out_flat(out_ptr, t), buf, l_run, o_vals)
            # keep the id checks here: hoisted into the PV, their vmcnt wait also drained the next query's first tile
            fx.rocdl.sched_barrier(0)
            write_indices(W, V, ids_n, 0, topk, num_slots, IdxT)
            if W.lane < 16:
                write_indices(W, V, ids_nn, IDX_SLOTS, topk, num_slots, IdxT)
            if const_expr(dynamic) and W.wave == fx.Int32(4):
                claim_word[(j + 1) & 1] = fx.rocdl.readfirstlane(
                    fx.Int32.ir_type, claim
                )
            # Other waves read these ids (a slot-0 wave its partner's, on the buffer path) and the claim word after
            # a later loop-top barrier, which waits for no LDS op: the writes are complete before this wave gets
            # there
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.rocdl.sched_barrier(0)
            return q_next, t_n2

        # Claimed queries (64-bit path; the module docstring has the scheme). Wave 4 publishes its claim in one of
        # two LDS words, by query parity: a word is rewritten a query after its readers read it.
        claim_word = fx.make_view(
            fx.recast_iter(fx.Int32, smem.claims.ptr) + 2, fx.make_layout(2, 1)
        )
        # the counters sit right after the zero row (kv_ptr + zero_off: DIM zero bytes, then [claim counter, done
        # counter] as int32, zero between launches: the last block resets them). fx.llvm.atomic_add / atomic_sub
        # are an LLVM atomicrmw on the global pointer; they compile to device-scope atomics (sc0 sc1 in the ISA),
        # so blocks on different XCDs see each other's claims
        claim_ctr = fx.to_llvm_ptr(kv_ptr + zero_off + DIM)
        done_ctr = fx.to_llvm_ptr(kv_ptr + zero_off + (DIM + 4))
        dynamic = wide
        nq_max = nq + DYN_EXTRA
        if const_expr(not dynamic):
            for j, qstate in range(fx.Int32(0), nq, fx.Int32(1), init=[q0]):
                j = fx.Int32(j)
                # a loop that carries one value may hand it back bare
                q_vals = qstate[0] if isinstance(qstate, (list, tuple)) else qstate
                q_next, t_n2 = query_body(j, q_vals, b + j * G, b + (j + 1) * G)
                yield [q_next]
        else:
            for j, qstate in range(
                fx.Int32(0), nq_max, fx.Int32(1), init=[q0, b, b + G]
            ):
                j = fx.Int32(j)
                q_vals = qstate[0]
                t_cur = qstate[1]
                t_n1 = qstate[2]
                # typed, for the traced `if` below: an iteration past n_tok does nothing
                q_next = q_vals
                t_n2 = n_tok
                if t_cur < n_tok:
                    q_next, t_n2 = query_body(j, q_vals, t_cur, t_n1)
                yield [q_next, t_n1, t_n2]
        if const_expr(dynamic) and W.tid == fx.Int32(4 * WAVE):
            # one thread per block counts the block done; the last one zeroes both counters for the next launch
            old = fx.llvm.atomic_add(done_ctr, fx.Int32(1))
            if old == G - 1:
                v = fx.llvm.atomic_add(claim_ctr, fx.Int32(0))
                fx.llvm.atomic_sub(claim_ctr, v)
                fx.llvm.atomic_sub(done_ctr, G)

    @flyc.jit
    def launch(
        q_ptr: fx.Pointer,
        kv_ptr: fx.Pointer,
        idx_ptr: fx.Pointer,
        out_ptr: fx.Pointer,
        n_tok: fx.Int32,
        grid: fx.Int32,
        topk: fx.Int32,
        kv_stride: fx.Int32,
        num_slots: fx.Int32,
        sc: fx.Float32,
        zero_off: fx.Int64,
        stream: fx.Stream,
    ):
        sparse_mla_h32_fp8_kernel(
            q_ptr,
            kv_ptr,
            idx_ptr,
            out_ptr,
            n_tok,
            topk,
            kv_stride,
            num_slots,
            sc,
            zero_off,
        ).launch(grid=(grid, 1, 1), block=(THREADS, 1, 1), stream=stream)

    # The SLP vectorizer stays on: with it off ("llvm_options": {"slp-threshold": 100000}) no packed f32 (v_pk_*)
    # runs beside the other wave's MFMAs, but the buffer path is slower.
    launch.compile_hints = {
        "fast_fp_math": True,
        "unsafe_fp_math": True,
    }
    return launch
