# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Flash Attention forward for gfx11 (RDNA3 / RDNA3.5), bf16/f16.

Computed transposed so that every lane owns one query row:

  S^T[key, q] = K[key, :] . Q[q, :]          (A = K from LDS, B = Q in VGPRs)
  O^T[d, q]  += V^T[d, key] . P^T[key, q]    (A = V^T from LDS, B = P^T in VGPRs)

gfx11 WMMA takes v16 A/B operands (lanes 16-31 replicate lanes 0-15) and puts
lane L's accumulator element ``si`` at D[2*si + L/16][L%16]. The query is
therefore L%16 in both lane halves: the row max needs one xor-16 exchange and
the row sum stays per lane until the epilogue.

Q/K/V/O are contiguous BSHD. Batch and both sequence lengths are runtime
values. Every batch slice gets its own bounds-checked buffer descriptor, so
loads past a sequence end return zero and stores past it are dropped; keys past
the end are additionally masked to -inf when the KV length can have a tail.
``head_dim`` only needs to be a multiple of 8: it is zero-padded to the WMMA K
of 16 inside the kernel.
"""

import math as host_math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ..kernels_common import LOG2E as _LOG2E
from ..tensor_shim import (
    _run_compiled,
    buf_base_i64,
    buf_copy_load,
    buf_copy_store,
    buf_scalar_load,
    ptr_arg,
    ptr_buf_tensor,
)
from .compact_index_gfx11 import ENCODING, STEP

KERNEL_NAME = "flash_attn_func_gfx11_kernel"

WAVE_SIZE = 32
WMMA_MNK = 16
LDS_LIMIT_BYTES = 65536
NEG_BIG = -1.0e30  # finite: NEG_BIG - m stays finite, exp2 of it is exactly 0
_LN2 = host_math.log(2.0)

# K rows and V^T rows are padded by 8 elements: keeps every v8 LDS access
# 16-byte aligned and makes the 16 row reads of one WMMA operand bank-conflict free.
LDS_PAD = 8


def _wmma(a, b, acc, is_bf16):
    # gfx11 uses replicated 16-element operands and a raw f32 accumulator.
    # Keep the existing ROCDL operand ABI for both dense and varlen.
    if const_expr(is_bf16):
        return fx.rocdl.wmma_f32_16x16x16_bf16(
            acc.type, a.bitcast(fx.Int16), b.bitcast(fx.Int16), acc
        ).result
    return fx.rocdl.wmma_f32_16x16x16_f16(acc.type, a, b, acc).result


def _lds_barrier():
    # Waits on LDS only. gpu.barrier() also drains vmcnt, which would block on
    # the next tile's global prefetch issued at the top of the iteration.
    _llvm.inline_asm(
        res=None,
        operands_=[],
        asm_string="s_waitcnt lgkmcnt(0)\ns_barrier",
        constraints="",
        has_side_effects=True,
    )


def _exp2(x):
    # Use the native base-2 operation directly, without fast-math rewrites.
    # Arguments are <= 0 (<= -huge for masked keys); a flushed denormal is fine.
    return fx.Float32(fx.rocdl.exp2(T.f32, fx.Float32(x).ir_value()))


def _log2(x):
    # Match the native base-2 operation used by the online softmax.
    # The row sum is >= 1 except on rows without visible keys.
    return fx.Float32(fx.rocdl.log(T.f32, fx.Float32(x).ir_value()))


def lds_bytes(head_dim, block_n, double_buffer, elem_bytes=2):
    """LDS footprint of one configuration (K tile + V^T tile, times buffers)."""
    dp = -(-head_dim // WMMA_MNK) * WMMA_MNK
    one = (block_n * (dp + LDS_PAD) + dp * (block_n + LDS_PAD)) * elem_bytes
    return one * (2 if double_buffer else 1)


def build_flash_attn_func_module_gfx11(
    num_heads,
    head_dim,
    causal=False,
    dtype_str="bf16",
    sm_scale=None,
    kv_tail=True,
    num_waves=16,
    block_n=32,
    vt_rows=2,
    double_buffer=True,
    head_group=None,
    waves_per_eu=None,
    unsafe_fp_math=True,
    fast_fp_math=True,
    q_token_stride=None,
    k_token_stride=None,
    v_token_stride=None,
    num_kv_heads=None,
    return_lse=False,
    head_strides=None,
    narrow_q=False,
    split_kv=1,
    guard_v_store=False,
    group_queries=False,
    sparse_block=0,
    sparse_capacity=0,
    compact_sparse=False,
):
    """Build the gfx11 Flash Attention forward kernel.

    Args:
        num_heads, head_dim: compile-time head geometry (``head_dim % 8 == 0``).
        sparse_block: logical square tile size, or zero for dense attention.
        sparse_capacity: maximum number of index entries per query tile.
        compact_sparse: use encoded live 16-key tiles and pretransposed V.
        narrow_q: read contiguous Q with element-aligned 16-bit buffer loads.
        split_kv: use this many nonempty KV partitions for one query. Supply
            partial as contiguous FP32 [batch, heads, split_kv, head_dim + 4].
        causal: top-left aligned causal mask; the caller guarantees Lq == Lk.
        kv_tail: mask keys at or past ``seq_kv``. Pass False only when the KV
            length is a multiple of ``block_n``.
        num_waves: waves per workgroup; each wave owns 16 query rows.
        block_n: keys per main-loop tile (multiple of 16).
        vt_rows: keys packed per LDS write in the V -> V^T transpose (2, 4, 8).
        group_queries: pack waves belonging to the same K/V head into one
            block across query heads for noncausal GQA.
        guard_v_store: skip duplicate V stores when one block per thread suffices.
        double_buffer: ping-pong the K/V^T tile in LDS (one barrier per tile).
            Dropped automatically when two buffers do not fit in LDS.
        head_group: heads walked fastest in the block order (``None`` = all of
            them, 1 = one head at a time). See the block mapping in the kernel.
        waves_per_eu: ``rocdl.waves_per_eu`` occupancy hint.
        q_token_stride, k_token_stride, v_token_stride: elements between
            consecutive tokens of Q / K / V (``None`` = plain BSHD: ``num_heads *
            head_dim`` for Q, ``num_kv_heads * head_dim`` for K / V). Larger values read views of a packed tensor such as
            ``[B, S, 3, H, D]`` in place.
            A stride of D with multiple heads selects dense BHSD storage.
            O is always plain BSHD.
        head_strides: optional Q, K and V head strides in elements for
            token-major inputs such as ``[B, S, H, 3, D]``. Defaults to D.
            Dense BHSD uses D here and derives head offsets from sequence length.
        num_kv_heads: K / V heads (``None`` = ``num_heads``). Fewer than
            ``num_heads`` is GQA / MQA: query head ``h`` reads K / V head
            ``h // (num_heads // num_kv_heads)``; ``num_heads`` must be a multiple.
        return_lse: also write the natural-log softmax log-sum-exp of every query
            row, fp32 ``[batch, num_heads, seq_q]``, to the ``LSE`` launch argument.

    Returns:
        ``launch(Q, K, V, O, batch, seq_q, seq_kv, stream=..., q_batch_stride=...,
        k_batch_stride=..., v_batch_stride=..., lse=...)``; batch strides are in
        elements and default to plain BSHD; ``lse`` is required with ``return_lse``.

    The builder does not check launch arguments. ``flydsl_flash_attn_func`` does;
    a direct caller must guarantee ``seq_q, seq_kv >= 1``, ``sm_scale > 0``, every
    batch slice of Q / K / V / O below 2 GiB (32-bit buffer offsets; the dropped
    stores past ``head_dim`` rely on it), 16-byte aligned tensors (except narrow Q), and O as plain
    BSHD.
    """
    if head_dim % 8 != 0 or head_dim <= 0:
        raise ValueError(f"head_dim must be a positive multiple of 8, got {head_dim}")
    if dtype_str not in ("bf16", "f16"):
        raise ValueError(f"dtype_str must be bf16 or f16, got {dtype_str!r}")
    if block_n % WMMA_MNK != 0 or vt_rows not in (2, 4, 8) or block_n % vt_rows != 0:
        raise ValueError(f"unsupported block_n={block_n} / vt_rows={vt_rows}")

    H = num_heads
    D = head_dim
    HKV = num_heads if num_kv_heads is None else int(num_kv_heads)
    if HKV < 1 or H % HKV != 0:
        raise ValueError(f"num_heads={H} must be a multiple of num_kv_heads={HKV}")
    GROUP = H // HKV  # query heads per K/V head
    if group_queries and (
        causal or GROUP == 1 or split_kv != 1 or head_group is not None
    ):
        raise ValueError(
            "group_queries requires noncausal GQA without splits or head_group"
        )
    if head_group is None:
        head_group = num_heads
    HEAD_GROUP = head_group if head_group >= 1 and num_heads % head_group == 0 else 1
    if split_kv != 1 and (
        D != 128 or causal or num_waves != 1 or not 2 <= split_kv <= 32
    ):
        raise ValueError("invalid gfx11 split-KV configuration")
    # Each partition writes one FP32 numerator per channel and the local
    # (maximum, denominator). Keep the next row 16-byte aligned.
    PART = D + 4
    DP = -(-D // WMMA_MNK) * WMMA_MNK
    ND = DP // WMMA_MNK
    BLOCK_M = WMMA_MNK * num_waves
    BLOCK_N = block_n
    if sparse_block and (
        sparse_block not in (64, 128)
        or sparse_block % BLOCK_M
        or sparse_block % BLOCK_N
        or not 0 < sparse_capacity < 2**29
        or causal
        or kv_tail
        or return_lse
        or group_queries
        or split_kv != 1
    ):
        raise ValueError("invalid gfx11 block-sparse geometry or mode")
    if compact_sparse and (
        not sparse_block
        or BLOCK_N != STEP
        or D != 128
        or num_waves != 4
        or v_token_stride != D
    ):
        raise ValueError("invalid compact sparse tile or packed V stride")
    SUBTILES = sparse_block // BLOCK_N
    NK = BLOCK_N // WMMA_MNK
    THREADS = num_waves * WAVE_SIZE
    TOK = H * D  # elements between consecutive Q / O tokens (BSHD)
    TOK_KV = HKV * D  # elements of one K / V token row
    TOK_Q = TOK if q_token_stride is None else int(q_token_stride)
    TOK_K = TOK_KV if k_token_stride is None else int(k_token_stride)
    TOK_V = TOK_KV if v_token_stride is None else int(v_token_stride)
    HQ, HK, HV = (D, D, D) if head_strides is None else head_strides

    def input_span(name, heads, tok, stride):
        # Last element addressed in a token, relative to this view's base.
        span = (heads - 1) * stride + D
        if stride < D or stride % 8 or tok % 8:
            raise ValueError(f"invalid {name} strides: token={tok}, head={stride}")
        if tok < span and not (tok == D and stride == D):
            raise ValueError(f"{name}_token_stride={tok} is smaller than {span}")
        return span

    if narrow_q and (TOK_Q != TOK or HQ != D):
        raise ValueError("narrow Q must be dense BSHD")
    Q_SPAN = input_span("q", H, TOK_Q, HQ)
    K_SPAN = input_span("k", HKV, TOK_K, HK)
    V_SPAN = input_span("v", HKV, TOK_V, HV)
    is_bf16 = dtype_str == "bf16"
    elem = fx.BFloat16 if is_bf16 else fx.Float16

    if lds_bytes(D, BLOCK_N, False) > LDS_LIMIT_BYTES:
        # A launch over the LDS limit leaves the HIP context unusable; refuse here.
        raise ValueError(
            f"head_dim={D}, block_n={BLOCK_N} exceeds {LDS_LIMIT_BYTES} B of LDS"
        )
    double_buffer = double_buffer and lds_bytes(D, BLOCK_N, True) <= LDS_LIMIT_BYTES
    NBUF = 2 if double_buffer else 1

    K_ROW = DP + LDS_PAD
    V_ROW = BLOCK_N + LDS_PAD
    K_SIZE = BLOCK_N * K_ROW
    BUF = K_SIZE + DP * V_ROW

    K_CHUNKS = BLOCK_N * (D // 8)  # one 8-element chunk per (key, d0)
    K_PER_THR = -(-K_CHUNKS // THREADS)
    DBLKS = D // 8
    V_BLOCKS = (BLOCK_N // vt_rows) * DBLKS  # vt_rows keys x 8 d per block
    V_PER_THR = -(-V_BLOCKS // THREADS)

    if sm_scale is None:
        sm_scale = 1.0 / host_math.sqrt(D)
    SCALE_LOG2 = float(sm_scale) * _LOG2E
    CONCAT16 = list(range(16))

    @fx.struct
    class SharedStorage:
        kv: fx.Array[elem, BUF * NBUF, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def flash_attn_func_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        LSE: fx.Pointer,
        Indices: fx.Pointer,
        Counts: fx.Pointer,
        Sizes: fx.Pointer,
        seq_q: fx.Int32,
        seq_kv: fx.Int32,
        q_bstride: fx.Int32,
        k_bstride: fx.Int32,
        v_bstride: fx.Int32,
    ):
        lds_ptr = fx.SharedAllocator().allocate(SharedStorage).peek().kv.ptr

        def lds_view(off, n):
            p = fx.recast_iter(
                elem, fx.add_offset(lds_ptr, fx.make_int_tuple(fx.Int32(off)))
            )
            return fx.make_view(p, fx.make_layout(n, 1))

        def lds_v16(off):
            return Vec(lds_view(off, 8).load()).shuffle(
                Vec(lds_view(off + 8, 8).load()), CONCAT16
            )

        tid = fx.thread_idx.x
        bat = fx.block_idx.z
        n_qblk = (seq_q + (BLOCK_M - 1)) // BLOCK_M
        lin = fx.block_idx.x
        if const_expr(group_queries):
            # All waves share the same K/V tile. Interleave Q heads before
            # advancing to the next 16 rows. Surplus waves address rows past
            # seq_q, where the per-batch or per-head descriptors drop stores.
            kv_head = lin % HKV
            index = (lin // HKV) * num_waves + tid // WAVE_SIZE
            head = kv_head * GROUP + index % GROUP
            wave = index // GROUP
            qblk = fx.Int32(0)
        else:
            # Linear block id -> (head, qblk), HEAD_GROUP heads fastest. In BSHD one
            # token row holds every head, so workgroups resident together that cover
            # several heads of the same tokens share pages; walking one head at a time
            # instead sweeps the whole tensor touching 2*D bytes per row, which on
            # gfx1151 measured up to 4x slower (address translation bound) once a batch
            # slice passed ~128 MiB.
            per_group = n_qblk * HEAD_GROUP
            grp = lin // per_group
            rem = lin - grp * per_group
            head = grp * HEAD_GROUP + rem % HEAD_GROUP
            qblk = rem // HEAD_GROUP
            wave = tid // WAVE_SIZE
            kv_head = head // GROUP if GROUP > 1 else head
        lane = tid % WAVE_SIZE
        l16 = lane % 16
        hh = lane // 16
        is_h0 = hh == 0

        n_kv_tiles = (seq_kv + (BLOCK_N - 1)) // BLOCK_N
        # Partition whole tiles so only the final split can contain tail keys.
        first_tile = fx.Int32(0)
        if const_expr(split_kv > 1):
            split_id = fx.block_idx.y
            first_tile = (split_id * n_kv_tiles) // split_kv
            n_kv_tiles = ((split_id + 1) * n_kv_tiles) // split_kv - first_tile
        if const_expr(causal):
            # Longest rows first: the diagonal blocks have the most KV tiles.
            qblk = n_qblk - 1 - qblk

        def batch_buf(ptr, seqlen, tok, row, bstride):
            # Bounded per batch slice, up to the end of its last token's row: the
            # kernel relies on OOB loads returning 0 (rows past seq_q / seq_kv)
            # and OOB stores being dropped. With a token stride above H*D (packed
            # views) the bytes between rows belong to other tensors and are never
            # addressed. row includes gaps between heads, excluding trailing padding.
            slice_bytes = (fx.Int64(seqlen) * tok - (tok - row)) * 2
            base = buf_base_i64(ptr) + fx.Int64(bat) * fx.Int64(bstride) * 2
            return ptr_buf_tensor(
                base,
                elem=elem,
                unit_elems=8,
                unit_stride=1,
                num_records_bytes=slice_bytes,
            )

        # For dense BHSD, scope each descriptor to one head. Padded tile
        # loads past its last token must not read into the next head.
        def input_buf(ptr, seqlen, tok, row, bstride, h):
            if const_expr(tok == D and row > D):
                base = (
                    buf_base_i64(ptr)
                    + (
                        fx.Int64(bat) * fx.Int64(bstride)
                        + fx.Int64(h) * fx.Int64(seqlen) * D
                    )
                    * 2
                )
                return ptr_buf_tensor(
                    base,
                    elem=elem,
                    unit_elems=8,
                    unit_stride=1,
                    num_records_bytes=fx.Int64(seqlen) * D * 2,
                )
            return batch_buf(ptr, seqlen, tok, row, bstride)

        if const_expr(narrow_q):
            q_buf = ptr_buf_tensor(
                buf_base_i64(Q) + fx.Int64(bat) * fx.Int64(q_bstride) * 2,
                elem=elem,
                unit_elems=1,
                num_records_bytes=fx.Int64(seq_q) * TOK * 2,
            )
        else:
            q_buf = input_buf(Q, seq_q, TOK_Q, Q_SPAN, q_bstride, head)
        k_buf = input_buf(K, seq_kv, TOK_K, K_SPAN, k_bstride, kv_head)
        v_buf = input_buf(V, seq_kv, TOK_V, V_SPAN, v_bstride, kv_head)
        o_buf = batch_buf(O, seq_q, TOK, TOK, seq_q * TOK)

        def g_load8(buf, off):
            return buf_copy_load(buf, off, elem=elem, unit_elems=8)

        def q_load8(off):
            if const_expr(narrow_q):
                return Vec.from_elements(
                    [
                        buf_copy_load(q_buf, off + j, elem=elem, unit_elems=1)
                        for j in range_constexpr(8)
                    ],
                    elem,
                )
            return g_load8(q_buf, off)

        def tok_off(tok, stride=TOK, head_stride=D):
            if const_expr(stride == D and TOK > D):
                return tok * stride
            return tok * stride + head * head_stride

        def kv_off(tok, stride, head_stride):
            if const_expr(stride == D and TOK_KV > D):
                return tok * stride
            return tok * stride + kv_head * head_stride

        # ---- Q -> VGPRs as WMMA B operands (zero past seq_q / past head_dim) ----
        zero_e8 = Vec.filled(8, 0.0, elem)
        q_row = qblk * BLOCK_M + wave * 16 + l16
        q_base = tok_off(q_row, TOK_Q, HQ)
        q_vecs = []
        for c in range_constexpr(ND):
            lo = zero_e8
            hi = zero_e8
            if const_expr(16 * c < D):
                lo = q_load8(q_base + 16 * c)
            if const_expr(16 * c + 8 < D):
                hi = q_load8(q_base + 16 * c + 8)
            q_vecs.append(Vec(lo).shuffle(Vec(hi), CONCAT16))

        if const_expr(causal):
            n_tiles = ((qblk + 1) * BLOCK_M + (BLOCK_N - 1)) // BLOCK_N
            n_tiles = (n_tiles < n_kv_tiles).select(n_tiles, n_kv_tiles)
        else:
            n_tiles = n_kv_tiles

        # ---- K / V tile staging: global -> VGPRs -> LDS (K row-major, V^T) ----
        if const_expr(sparse_block > 0):
            # Each wave in this workgroup reads the same shortlist. The list
            # describes logical blocks, independent of the physical LDS tile.
            nq = seq_q // sparse_block
            nk = seq_kv // sparse_block
            meta_row = (bat * H + head) * nq + qblk // (sparse_block // BLOCK_M)
            rows = (fx.Int64(bat) + 1) * H * fx.Int64(nq)
            idx_buf = ptr_buf_tensor(
                Indices, num_records_bytes=rows * sparse_capacity * 4
            )
            count_buf = ptr_buf_tensor(Counts, num_records_bytes=rows * 4)
            size_buf = ptr_buf_tensor(Sizes, num_records_bytes=fx.Int64(nk) * 4)
            count = fx.Int32(buf_scalar_load(count_buf, meta_row))
            count = (count > 0).select(count, fx.Int32(0))
            count = (count > sparse_capacity).select(fx.Int32(sparse_capacity), count)
            n_tiles = count if const_expr(compact_sparse) else count * SUBTILES

        def sparse_id(tile):
            slot = tile if const_expr(compact_sparse) else tile // SUBTILES
            pos = meta_row * sparse_capacity + slot
            block = fx.Int32(buf_scalar_load(idx_buf, pos))
            if const_expr(compact_sparse):
                return block
            block = (block < 0).select(fx.Int32(0), block)
            return (block < nk).select(block, fx.Int32(0))

        def k_chunk(i):
            chunk = tid + i * THREADS
            if const_expr(K_PER_THR * THREADS > K_CHUNKS):
                # Surplus threads redo the last chunk: same data, same address.
                chunk = (chunk < K_CHUNKS).select(chunk, K_CHUNKS - 1)
            return chunk

        def v_block(i):
            blk = tid + i * THREADS
            if const_expr(V_PER_THR * THREADS > V_BLOCKS):
                blk = (blk < V_BLOCKS).select(blk, V_BLOCKS - 1)
            return blk

        def gload_tile(tile):
            if const_expr(compact_sparse):
                key0 = (sparse_id(tile) // ENCODING) * STEP
            elif const_expr(sparse_block > 0):
                key0 = sparse_id(tile) * sparse_block + (tile % SUBTILES) * BLOCK_N
            else:
                key0 = (first_tile + tile) * BLOCK_N
            kregs = []
            for i in range_constexpr(K_PER_THR):
                chunk = k_chunk(i)
                row = chunk // DBLKS
                kregs.append(
                    g_load8(k_buf, kv_off(key0 + row, TOK_K, HK) + (chunk % DBLKS) * 8)
                )
            vregs = []
            if const_expr(compact_sparse):
                # One [D, 16] block per step, two aligned loads per channel.
                for i in range_constexpr(K_PER_THR):
                    chunk = k_chunk(i)
                    vregs.append(g_load8(v_buf, key0 * D + chunk * 8))
            else:
                for i in range_constexpr(V_PER_THR):
                    blk = v_block(i)
                    kb0 = key0 + (blk // DBLKS) * vt_rows
                    d0 = (blk % DBLKS) * 8
                    vregs.append(
                        [
                            g_load8(v_buf, kv_off(kb0 + r, TOK_V, HV) + d0)
                            for r in range_constexpr(vt_rows)
                        ]
                    )
            return kregs, vregs

        def store_v_tile(vregs, bb):
            for i in range_constexpr(V_PER_THR):
                blk = v_block(i)
                krow0 = (blk // DBLKS) * vt_rows
                d0 = (blk % DBLKS) * 8
                # Dword t of a row holds d0+2t (low half) and d0+2t+1 (high half);
                # pair up consecutive keys of one d into dwords along V^T rows.
                words = [Vec(r).bitcast(fx.Int32) for r in vregs[i]]
                for t in range_constexpr(4):
                    lo_w = []
                    hi_w = []
                    for pr in range_constexpr(vt_rows // 2):
                        a = fx.Int32(words[2 * pr][t])
                        b = fx.Int32(words[2 * pr + 1][t])
                        lo_w.append((a & 0xFFFF) | (b << 16))
                        hi_w.append(a.shrui(fx.Int32(16)) | (b & fx.Int32(-65536)))
                    for half, ws in ((0, lo_w), (1, hi_w)):
                        dst = bb + K_SIZE + (d0 + 2 * t + half) * V_ROW + krow0
                        lds_view(dst, vt_rows).store(
                            Vec.from_elements(ws, fx.Int32).bitcast(elem)
                        )

        def store_tile(regs, bb):
            kregs, vregs = regs
            for i in range_constexpr(K_PER_THR):
                chunk = k_chunk(i)
                lds_view(bb + (chunk // DBLKS) * K_ROW + (chunk % DBLKS) * 8, 8).store(
                    Vec(kregs[i])
                )
            if const_expr(compact_sparse):
                for i in range_constexpr(K_PER_THR):
                    chunk = k_chunk(i)
                    dst = bb + K_SIZE + (chunk // 2) * V_ROW + (chunk % 2) * 8
                    lds_view(dst, 8).store(Vec(vregs[i]))
            elif const_expr(guard_v_store and V_BLOCKS < THREADS):
                # Extra threads read the last block. Only its owner needs to
                # transpose and store it. All threads still reach the barrier.
                if tid < V_BLOCKS:
                    store_v_tile(vregs, bb)
            else:
                store_v_tile(vregs, bb)

        if const_expr(DP != D):
            # K pad columns [D, DP) feed the S^T WMMA but are never loaded. LDS is
            # uninitialized and NaN * 0 = NaN, so zero them once per buffer.
            for i in range_constexpr(-(-BLOCK_N // THREADS)):
                zrow = tid + i * THREADS
                zrow = (zrow < BLOCK_N).select(zrow, BLOCK_N - 1)
                for b in range_constexpr(NBUF):
                    lds_view(b * BUF + zrow * K_ROW + D, 8).store(zero_e8)

        # ---- P^T operand assembly ----
        def pack2(a, b):
            """Two f32 P values in [0, 1] -> one dword of elem, a in the low half."""
            if const_expr(is_bf16):
                # Round-to-nearest-even without the NaN guard (P is never NaN):
                # gfx11 has no f32 -> bf16 convert instruction.
                ra = a.bitcast(fx.Int32)
                rb = b.bitcast(fx.Int32)
                ra = ra + 0x7FFF + (ra.shrui(fx.Int32(16)) & 1)
                rb = rb + 0x7FFF + (rb.shrui(fx.Int32(16)) & 1)
                return fx.Int32(fx.rocdl.perm_b32(rb, ra, fx.Int32(0x07060302)))
            return Vec.from_elements([a.to(elem), b.to(elem)], elem).bitcast(fx.Int32)[
                0
            ]

        # Lane L holds keys 2*si + L/16 of its query; the B operand wants all 16 keys
        # in order. After swapping packed pairs with lane L^16, one v_perm_b32 per
        # dword interleaves own/partner halves (selector depends on the lane half).
        sel_even = is_h0.select(fx.Int32(0x05040100), fx.Int32(0x01000504))
        sel_odd = is_h0.select(fx.Int32(0x07060302), fx.Int32(0x03020706))

        zero8 = Vec.filled(8, 0.0, fx.Float32)
        init = [fx.Float32(NEG_BIG), fx.Float32(0.0)] + [
            zero8 for _ in range_constexpr(ND)
        ]

        store_tile(gload_tile(fx.Int32(0)), 0)
        _lds_barrier()

        for j, state in range(0, n_tiles, 1, init=init):
            m_old = fx.Float32(state[0])
            l_old = fx.Float32(state[1])
            o_acc = [Vec(state[2 + i]) for i in range_constexpr(ND)]
            j32 = fx.Int32(j)
            cur = 0
            if const_expr(double_buffer):
                cur = (j32 & 1) * BUF

            nxt = j32 + 1
            nxt = (nxt < n_tiles).select(nxt, j32)
            next_regs = gload_tile(nxt)
            if const_expr(compact_sparse):
                valid = sparse_id(j32) % ENCODING
            elif const_expr(sparse_block > 0):
                size = fx.Int32(buf_scalar_load(size_buf, sparse_id(j32)))
                valid = size - (j32 % SUBTILES) * BLOCK_N
            # Keep the prefetch at the top of the body; the machine scheduler would
            # otherwise sink it next to its LDS store and lose the overlap.
            fx.rocdl.sched_barrier(0)

            # ---- S^T = K Q^T; c outer so consecutive WMMAs hit independent accs ----
            s_accs = [zero8 for _ in range_constexpr(NK)]
            for c in range_constexpr(ND):
                for kb in range_constexpr(NK):
                    a = lds_v16(cur + (kb * 16 + l16) * K_ROW + 16 * c)
                    s_accs[kb] = _wmma(a, q_vecs[c], s_accs[kb], is_bf16)

            s_vals = []
            for kb in range_constexpr(NK):
                acc = Vec(s_accs[kb])
                row = []
                for si in range_constexpr(8):
                    x = fx.Float32(acc[si])
                    if const_expr(causal or kv_tail):
                        key = (first_tile + j32) * BLOCK_N + kb * 16 + 2 * si + hh
                    if const_expr(causal):
                        x = (key > q_row).select(fx.Float32(NEG_BIG), x)
                    if const_expr(kv_tail):
                        x = (key >= seq_kv).select(fx.Float32(NEG_BIG), x)
                    if const_expr(sparse_block > 0):
                        col = hh + (kb * 16 + 2 * si)
                        x = (col >= valid).select(fx.Float32(NEG_BIG), x)
                    row.append(x)
                s_vals.append(row)

            # ---- online softmax; m in raw S units, the scale folds into one fma ----
            m_loc = s_vals[0][0]
            for kb in range_constexpr(NK):
                for si in range_constexpr(8):
                    if const_expr(kb != 0 or si != 0):
                        m_loc = fx.maxnumf(m_loc, s_vals[kb][si])
            m_loc = fx.maxnumf(m_loc, m_loc.shuffle_xor(16, WAVE_SIZE))
            m_new = fx.maxnumf(m_old, m_loc)
            alpha = _exp2((m_old - m_new) * SCALE_LOG2)
            neg_mc = m_new * (-SCALE_LOG2)
            l_new = l_old * alpha
            o_acc = [
                Vec.from_elements(
                    [fx.Float32(o[si]) * alpha for si in range_constexpr(8)], fx.Float32
                )
                for o in o_acc
            ]

            for kb in range_constexpr(NK):
                own = []
                for si in range_constexpr(8):
                    p = _exp2(fx.fma(s_vals[kb][si], fx.Float32(SCALE_LOG2), neg_mc))
                    if const_expr(sparse_block > 0):
                        # A zero-length subtile can precede the first valid key.
                        p = (valid > 0).select(p, fx.Float32(0.0))
                    l_new = l_new + p
                    own.append(p)
                ownp = [
                    pack2(own[2 * j2], own[2 * j2 + 1]) for j2 in range_constexpr(4)
                ]
                partp = [
                    ownp[j2].shuffle_xor(16, WAVE_SIZE) for j2 in range_constexpr(4)
                ]
                dwords = []
                for j2 in range_constexpr(4):
                    dwords.append(
                        fx.Int32(fx.rocdl.perm_b32(partp[j2], ownp[j2], sel_even))
                    )
                    dwords.append(
                        fx.Int32(fx.rocdl.perm_b32(partp[j2], ownp[j2], sel_odd))
                    )
                p_vec = Vec.from_elements(dwords, fx.Int32).bitcast(elem)
                for dc in range_constexpr(ND):
                    a = lds_v16(cur + K_SIZE + (dc * 16 + l16) * V_ROW + kb * 16)
                    o_acc[dc] = Vec(_wmma(a, p_vec, o_acc[dc], is_bf16))

            if const_expr(double_buffer):
                # The other buffer was last read in iteration j-1 and every wave has
                # passed that iteration's barrier, so it is free to overwrite now.
                store_tile(next_regs, BUF - cur)
                _lds_barrier()
            else:
                _lds_barrier()
                store_tile(next_regs, 0)
                _lds_barrier()

            results = yield [m_new, l_new] + o_acc

        # ---- epilogue: O = O^T / l, 128-bit stores ----
        l_fin = fx.Float32(results[1])
        l_fin = l_fin + l_fin.shuffle_xor(16, WAVE_SIZE)
        if const_expr(sparse_block > 0):
            l_fin = (l_fin > 0.0).select(l_fin, fx.Float32(1.0))
        inv = fx.Float32(1.0) / l_fin
        if const_expr(split_kv > 1):
            # The only live query is row zero. Its two lanes write the
            # numerator without rounding. Lane zero also writes (m, l).
            off_part = (bat * H + head) * split_kv + fx.block_idx.y
            p_base = buf_base_i64(O) + fx.Int64(off_part) * (PART * 4)
            p_buf = ptr_buf_tensor(
                p_base,
                elem=fx.Float32,
                unit_elems=4,
                unit_stride=1,
                num_records_bytes=fx.Int64(PART * 4),
            )
            stats = Vec.from_elements(
                [fx.Float32(results[0]), l_fin, fx.Float32(0.0), fx.Float32(0.0)],
                fx.Float32,
            )
            buf_copy_store(
                p_buf, (tid == 0).select(D, PART), stats, elem=fx.Float32, unit_elems=4
            )
            inv = fx.Float32(1.0)
        # Use the shared wave mapping for grouped queries. Recompute the
        # ordinary row here to avoid keeping it live across the main loop.
        if const_expr(group_queries):
            q_row_fin = q_row
        else:
            q_row_fin = qblk * BLOCK_M + (tid // WAVE_SIZE) * 16 + (tid % 16)
        q_base = tok_off(q_row_fin)
        for dc in range_constexpr(ND):
            if const_expr(dc * 16 < D):
                o = Vec(results[2 + dc])
                # Lane L holds d = 16*dc + 2*si + L/16. After a swap with lane L^16
                # both lanes see all 16 d of the query; lanes 0-15 store d 0..7 and
                # lanes 16-31 store d 8..15.
                own = [fx.Float32(o[si]) * inv for si in range_constexpr(8)]
                part = [own[si].shuffle_xor(16, WAVE_SIZE) for si in range_constexpr(8)]
                ev = [is_h0.select(own[si], part[si]) for si in range_constexpr(8)]
                od = [is_h0.select(part[si], own[si]) for si in range_constexpr(8)]
                if const_expr(split_kv > 1):
                    for half in range_constexpr(2):
                        values = []
                        for pair in range_constexpr(2):
                            pos = 2 * half + pair
                            values.append(is_h0.select(ev[pos], ev[pos + 4]))
                            values.append(is_h0.select(od[pos], od[pos + 4]))
                        index = (l16 == 0).select(dc * 16 + hh * 8 + half * 4, PART)
                        buf_copy_store(
                            p_buf,
                            index,
                            Vec.from_elements(values, fx.Float32),
                            elem=fx.Float32,
                            unit_elems=4,
                        )
                else:
                    out = []
                    for si in range_constexpr(4):
                        out.append(is_h0.select(ev[si], ev[si + 4]).to(elem))
                        out.append(is_h0.select(od[si], od[si + 4]).to(elem))
                    off = q_base + dc * 16 + hh * 8
                    if const_expr(dc * 16 + 8 >= D):
                        # D % 16 == 8: the upper half is padding. Point it past the
                        # descriptor bound so the hardware drops the store.
                        off = is_h0.select(off, 0x3FFFFFFF)
                    buf_copy_store(
                        o_buf,
                        off,
                        Vec.from_elements(out, elem),
                        elem=elem,
                        unit_elems=8,
                    )

        if const_expr(return_lse and split_kv == 1):
            # lse = scale * m + ln(l), m in raw S units: in log2 units first, then
            # times ln 2. Both lane halves hold the row's m and l; lanes 0-15
            # store. One [seq_q] fp32 row per (batch, head); rows past seq_q and
            # the upper lane half are pointed past the bound and dropped.
            lse = (
                fx.Float32(results[0]) * fx.Float32(SCALE_LOG2) + _log2(l_fin)
            ) * fx.Float32(_LN2)
            lse_base = buf_base_i64(LSE) + (
                (fx.Int64(bat) * H + fx.Int64(head)) * fx.Int64(seq_q) * 4
            )
            lse_buf = ptr_buf_tensor(
                lse_base,
                elem=fx.Float32,
                unit_elems=1,
                num_records_bytes=fx.Int64(seq_q) * 4,
            )
            buf_copy_store(
                lse_buf,
                is_h0.select(q_row_fin, seq_q),
                lse,
                elem=fx.Float32,
                unit_elems=1,
            )

    @flyc.kernel(known_block_size=[WAVE_SIZE, 1, 1])
    def merge_partitions(P: fx.Pointer, O: fx.Pointer, LSE: fx.Pointer):
        # One wave per query head, four adjacent channels per lane.
        row = fx.block_idx.x
        lane = fx.thread_idx.x
        base = buf_base_i64(P) + fx.Int64(row) * (split_kv * PART * 4)
        src = ptr_buf_tensor(
            base,
            elem=fx.Float32,
            unit_elems=4,
            unit_stride=1,
            num_records_bytes=fx.Int64(split_kv * PART * 4),
        )
        stats = []
        values = []
        for part in range_constexpr(split_kv):
            stats.append(
                buf_copy_load(src, part * PART + D, elem=fx.Float32, unit_elems=4)
            )
            values.append(
                buf_copy_load(
                    src, part * PART + lane * 4, elem=fx.Float32, unit_elems=4
                )
            )
        maximum = fx.Float32(stats[0][0])
        for part in range_constexpr(1, split_kv):
            maximum = fx.maxnumf(maximum, fx.Float32(stats[part][0]))
        denom = fx.Float32(0.0)
        sums = [fx.Float32(0.0) for _ in range_constexpr(4)]
        for part in range_constexpr(split_kv):
            weight = _exp2((fx.Float32(stats[part][0]) - maximum) * SCALE_LOG2)
            denom = fx.fma(weight, fx.Float32(stats[part][1]), denom)
            sums = [
                fx.fma(weight, fx.Float32(values[part][j]), sums[j])
                for j in range_constexpr(4)
            ]
        inv = fx.Float32(1.0) / denom
        result = Vec.from_elements(
            [(sums[j] * inv).to(elem) for j in range_constexpr(4)], elem
        )
        dst = ptr_buf_tensor(
            buf_base_i64(O) + fx.Int64(row) * D * 2,
            elem=elem,
            unit_elems=4,
            unit_stride=1,
            num_records_bytes=fx.Int64(D * 2),
        )
        buf_copy_store(dst, lane * 4, result, elem=elem, unit_elems=4)
        if const_expr(return_lse):
            lse = (maximum * SCALE_LOG2 + _log2(denom)) * _LN2
            lbuf = ptr_buf_tensor(
                buf_base_i64(LSE) + fx.Int64(row) * 4,
                elem=fx.Float32,
                unit_elems=1,
                num_records_bytes=fx.Int64(4),
            )
            buf_copy_store(lbuf, lane, lse, elem=fx.Float32, unit_elems=1)

    @flyc.jit
    def launch_flash_attn_func(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        LSE: fx.Pointer,
        P: fx.Pointer,
        batch_size: fx.Int32,
        seq_q: fx.Int32,
        seq_kv: fx.Int32,
        q_bstride: fx.Int32,
        k_bstride: fx.Int32,
        v_bstride: fx.Int32,
        stream: fx.Stream = fx.Stream(  # noqa: B008  framework idiom: default is evaluated once at import on purpose
            None
        ),
    ):
        if const_expr(group_queries):
            query_waves = ((seq_q + 15) // 16) * GROUP
            grid_x = ((query_waves + num_waves - 1) // num_waves) * HKV
        else:
            grid_x = ((seq_q + (BLOCK_M - 1)) // BLOCK_M) * H
        flash_attn_func_kernel(
            Q,
            K,
            V,
            P if const_expr(split_kv > 1) else O,
            LSE,
            O,  # Unused sparse arguments. Keep the dense host launch unchanged.
            O,
            O,
            seq_q,
            seq_kv,
            q_bstride,
            k_bstride,
            v_bstride,
            value_attrs={
                "rocdl.waves_per_eu": (
                    int(waves_per_eu)
                    if const_expr(waves_per_eu is not None and int(waves_per_eu) >= 1)
                    else None
                ),
            },
        ).launch(
            grid=(grid_x, split_kv, batch_size),
            block=(THREADS, 1, 1),
            stream=stream,
        )
        if const_expr(split_kv > 1):
            merge_partitions(P, O, LSE).launch(
                grid=(batch_size * H, 1, 1), block=(WAVE_SIZE, 1, 1), stream=stream
            )

    launch_flash_attn_func.compile_hints = {
        "fast_fp_math": fast_fp_math,
        "unsafe_fp_math": unsafe_fp_math,
    }

    @flyc.jit
    def launch_sparse(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        Indices: fx.Pointer,
        Counts: fx.Pointer,
        Sizes: fx.Pointer,
        batch_size: fx.Int32,
        seq_q: fx.Int32,
        seq_kv: fx.Int32,
        q_bstride: fx.Int32,
        k_bstride: fx.Int32,
        v_bstride: fx.Int32,
        stream: fx.Stream,
    ):
        flash_attn_func_kernel(
            Q,
            K,
            V,
            O,
            O,
            Indices,
            Counts,
            Sizes,
            seq_q,
            seq_kv,
            q_bstride,
            k_bstride,
            v_bstride,
        ).launch(
            grid=((seq_q // BLOCK_M) * H, 1, batch_size),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    launch_sparse.compile_hints = dict(launch_flash_attn_func.compile_hints)

    def _launch(
        Q,
        K,
        V,
        O,
        batch_size,
        seq_q,
        seq_kv,
        stream=None,
        q_batch_stride=None,
        k_batch_stride=None,
        v_batch_stride=None,
        lse=None,
        partial=None,
        sparse_meta=None,
    ):
        if return_lse and lse is None:
            raise ValueError(
                "built with return_lse=True: pass lse=, fp32 [batch, num_heads, seq_q]"
            )
        if split_kv > 1 and (
            seq_q != 1
            or partial is None
            or (seq_kv - 1) // BLOCK_N + 1 < split_kv
            or batch_size * H * split_kv >= 2**31
        ):
            raise ValueError("invalid split-KV launch")
        if bool(sparse_block) != (sparse_meta is not None):
            raise ValueError("sparse metadata does not match the kernel mode")
        if sparse_block:
            if seq_q % sparse_block or seq_kv % sparse_block:
                raise ValueError("expected padded sparse sequences")
            indices, counts, sizes = sparse_meta
            _run_compiled(
                launch_sparse,
                ptr_arg(Q),
                ptr_arg(K),
                ptr_arg(V),
                ptr_arg(O),
                ptr_arg(indices, fx.Int32),
                ptr_arg(counts, fx.Int32),
                ptr_arg(sizes, fx.Int32),
                batch_size,
                seq_q,
                seq_kv,
                seq_q * max(TOK, TOK_Q) if q_batch_stride is None else q_batch_stride,
                (
                    seq_kv * max(TOK_KV, TOK_K)
                    if k_batch_stride is None
                    else k_batch_stride
                ),
                (
                    seq_kv * max(TOK_KV, TOK_V)
                    if v_batch_stride is None
                    else v_batch_stride
                ),
                fx.Stream(None) if stream is None else stream,
            )
            return
        _run_compiled(
            launch_flash_attn_func,
            ptr_arg(Q),
            ptr_arg(K),
            ptr_arg(V),
            ptr_arg(O),
            ptr_arg(O if lse is None else lse),  # not read unless return_lse
            ptr_arg(O if partial is None else partial),
            batch_size,
            seq_q,
            seq_kv,
            seq_q * max(TOK, TOK_Q) if q_batch_stride is None else q_batch_stride,
            seq_kv * max(TOK_KV, TOK_K) if k_batch_stride is None else k_batch_stride,
            seq_kv * max(TOK_KV, TOK_V) if v_batch_stride is None else v_batch_stride,
            fx.Stream(None) if stream is None else stream,
        )

    _launch.block_m = BLOCK_M
    _launch.block_n = BLOCK_N
    _launch.double_buffer = double_buffer
    return _launch
