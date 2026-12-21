# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""FlyDSL varlen flash-attention forward for gfx950.

Packed Q and packed or paged K/V. Logical lengths drive the bottom-right
mask, physical starts address Q/K/V, O and LSE. K and V have independent
row widths. Streaming sink tokens are real keys, whereas a learned sink
contributes only to the softmax denominator. Dropout uses CK's Philox
mapping so its backward can reconstruct the mask from the saved state.

Algorithm:
  * one workgroup = 4 waves = block_m query rows of one (batch, head); a wave owns
    M = block_m / 4 rows and runs MxM MFMAs (16x16x32 for M=16, 32x32x16 for M=32);
  * per block_n-key tile, K and V rows go straight into LDS by async DMA (one buffer
    each): V(t) streams in under QK(t) and the softmax, K(t+1) under the softmax and
    PV(t);
  * S^T = K Q^T and O^T = V^T P^T, so each lane holds the scores / output of exactly
    one query row (lane % M) and the softmax state never moves between lanes except
    for the row max / sum over the 64 / M lanes sharing a row;
  * V stays row-major in LDS; V^T operands come from transposing ds_read_b64_tr_b16;
  * online softmax in base 2: the key tiles every row of the workgroup sees whole run
    first and without the mask, the tiles on a mask edge after them; the softmax scale
    folds into the exp2 FMA (a soft cap turns the scores into log2 units instead).
  * for a small query grid, multiple workgroups can cover disjoint KV tiles of
    the same query block. A second kernel combines their FP32 numerators and
    row sums at a common log2 origin before normalizing the output.
"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu, ptrtoint, range_constexpr, rocdl
from flydsl.expr.typing import Vector as Vec

from .tensor_shim import ptr_buf_tensor, torch_to_fx_dtype

LOG2E = math.log2(math.e)
LN2 = math.log(2.0)
WAVE = 64
NUM_WAVES = 4
THREADS = NUM_WAVES * WAVE
VEC = 8  # elements per 16-byte global load / LDS DMA chunk
# A/B operand elements per lane of the gfx950 16x16x32 and 32x32x16 bf16 / f16 MFMAs.
LANE_K = 8


@functools.cache
def build_varlen_fwd(
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    head_dim_v: int,
    dtype: torch.dtype,
    softmax_scale: float,
    masked: bool,
    logits_soft_cap: float = 0.0,
    has_sink: bool = False,
    has_lse: bool = False,
    block_m: int = 64,
    block_n: int = 64,
    sink_tokens: bool = False,
    softsign: bool = False,
    has_bias: bool = False,
    has_alibi: bool = False,
    page_size: int = 0,
    dropout_p: float = 0.0,
    store_rand: bool = False,
    kv_load: str = "global",
    num_splits: int = 1,
):
    """Specialize the arithmetic and memory layout, keeping lengths dynamic."""
    assert kv_load in ("global", "buffer")
    if kv_load == "buffer":
        assert not page_size and head_dim == head_dim_v
        assert head_dim in (64, 128, 256) or (
            head_dim == 80 and block_m == 64 and block_n == 128
        )
    if num_splits > 1:
        assert head_dim_v in (64, 128, 256)
        assert not (sink_tokens or has_sink or dropout_p or has_bias)
    rescale_margin = 6 if kv_load == "buffer" and not (has_alibi or dropout_p) else 0
    GROUP = num_heads // num_kv_heads
    elem = torch_to_fx_dtype(dtype)
    BLOCK_M, BLOCK_N = block_m, block_n
    M = BLOCK_M // NUM_WAVES  # MFMA M = N, also the query rows of one wave
    assert M in (16, 32) and head_dim % VEC == head_dim_v % VEC == 0
    # Round only the LDS layout to MFMA tiles. Global rows can end at any
    # 16-byte chunk, including halfway through a 16-wide MFMA.
    D = (head_dim + 15) // 16 * 16
    DV = (head_dim_v + M - 1) // M * M
    KD = 512 // M  # MFMA K
    GROUPS = WAVE // M  # lanes sharing one query row
    ACC = M * M // WAVE  # accumulator values per lane
    K_CHUNKS, V_CHUNKS = D // VEC, DV // VEC
    K_SWZ = min(K_CHUNKS & -K_CHUNKS, 16)
    V_SWZ = min(V_CHUNKS & -V_CHUNKS, 16)
    # QK steps as (head-dim offset, MFMA K); with M = 16, one 16x16x16 closes D % 32 == 16.
    QK_STEPS = [(o, KD) for o in range(0, D - D % KD, KD)]
    QK_STEPS += [(D - 16, 16)] if D % KD else []
    D_TILES = DV // M
    N_BLK = BLOCK_N // M
    PV_STEPS = BLOCK_N // KD
    RED_SHIFTS = [s for s in (16, 32) if s >= M]
    # Every thread issues the same number of DMA chunks; those past the tile land behind it.
    K_LOADS = (BLOCK_N * K_CHUNKS + THREADS - 1) // THREADS
    V_LOADS = (BLOCK_N * V_CHUNKS + THREADS - 1) // THREADS
    assert BLOCK_N % KD == 0
    SOFT_CAP = logits_soft_cap > 0.0
    # For a large cap the subtraction in 1 - 2/(1 + exp(2x)) loses
    # precision near zero. Use the regular tanh there.
    FAST_CAP = (
        0.0 < logits_soft_cap <= 128.0
        and not softsign
        and not has_bias
        and not has_alibi
    )
    # Fold a positive scale into exp2 only when no score transform
    # intervenes between the dot product and the row maximum.
    SCALE_FIRST = SOFT_CAP or has_bias or has_alibi or softmax_scale <= 0
    SCALE_LOG2E = softmax_scale * LOG2E
    RAND_WORDS = BLOCK_M * BLOCK_N // 4 if dropout_p else 0

    # Rotate K's four bank-select bits right by one for the 32-chunk rows
    # of the long HD256 kernel. The transposed V read has its own layout.
    K_ROT = 3 if kv_load == "buffer" and D == 256 else 1

    def swz(x, period, rot=1):
        """XOR key of an LDS row, rotated left by rot bits."""
        bits = period.bit_length() - 1
        if isinstance(x, int):
            return ((x << rot) | (x >> (bits - rot))) & (period - 1)
        return ((x << fx.Int32(rot)) | (x >> fx.Int32(bits - rot))) & fx.Int32(
            period - 1
        )

    # LDS DMA lands lane i of a wave at base + 16 * i, so K / V rows are unpadded:
    # 16-byte chunk s of row r holds global chunk s ^ swz(r % SWZ). The rotation keeps
    # the rows of a K read and the 4 rows x 2 chunks of a V^T read on distinct banks.
    @fx.struct
    class SharedStorage:
        k: fx.Array[elem, K_LOADS * THREADS * VEC, 16]
        v: fx.Array[elem, V_LOADS * THREADS * VEC, 16]
        rand: fx.Array[fx.Uint32, max(1, RAND_WORDS), 16]

    def gptr(base, off, ty, align):
        pt = fx.PointerType.get(
            ty.ir_type, address_space=fx.AddressSpace.Global, alignment=align
        )
        return fx.inttoptr(pt, base + fx.Int64(off) * fx.Int64(ty.width // 8))

    def gload(base, off, n, ty=elem):
        view = fx.make_view(
            gptr(base, off, ty, n * ty.width // 8), fx.make_layout(n, 1)
        )
        return Vec(view.load())

    def gstore(base, off, vec, ty=elem):
        n = vec.numel
        view = fx.make_view(
            gptr(base, off, ty, n * ty.width // 8), fx.make_layout(n, 1)
        )
        view.store(vec)

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def varlen_fwd_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        Lse: fx.Pointer,
        CuQ: fx.Pointer,
        CuK: fx.Pointer,
        Sink: fx.Pointer,
        PadQ: fx.Pointer,
        PadK: fx.Pointer,
        Pos: fx.Pointer,
        Table: fx.Pointer,
        Rng: fx.Pointer,
        Rand: fx.Pointer,
        q_s_tok: fx.Int32,
        q_s_head: fx.Int32,
        k_s_tok: fx.Int32,
        k_s_head: fx.Int32,
        v_s_tok: fx.Int32,
        v_s_head: fx.Int32,
        o_s_tok: fx.Int32,
        o_s_head: fx.Int32,
        lse_s_head: fx.Int32,
        pos_stride: fx.Int32,
        table_stride: fx.Int32,
        k_page: fx.Int32,
        v_page: fx.Int32,
        max_k: fx.Int32,
        sink_size: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        num_q_tiles: fx.Int32,
    ):
        def load_i32(base, idx):
            return gload(base, idx, 1, fx.Int32)[0]

        def imin(a, b):
            return fx.Int32((a < b).select(a, b))

        def imax(a, b):
            return fx.Int32((a > b).select(a, b))

        q_base = fx.Int64(ptrtoint(Q))
        k_base = fx.Int64(ptrtoint(K))
        v_base = fx.Int64(ptrtoint(V))
        o_base = fx.Int64(ptrtoint(O))
        lse_base = fx.Int64(ptrtoint(Lse))
        cuq_base = fx.Int64(ptrtoint(CuQ))
        cuk_base = fx.Int64(ptrtoint(CuK))
        sink_base = fx.Int64(ptrtoint(Sink))

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        k_lds = lds.k.ptr
        v_lds = lds.v.ptr

        if const_expr(kv_load == "buffer"):
            dma_atom = fx.make_copy_atom(fx.rocdl.cdna4.BufferLoadAsyncLDS128b(), elem)
        else:
            dma_atom = fx.make_copy_atom(fx.rocdl.cdna4.GlobalLoadAsyncLDS128b(), elem)

        def lds_load(base, off, n):
            return Vec(fx.make_view(base + fx.Int32(off), fx.make_layout(n, 1)).load())

        tr_atom = fx.make_copy_atom(fx.rocdl.cdna4.LDSReadTrans16_64b(), elem)

        def lds_load_tr(base, off):
            frag = fx.make_rmem_tensor(4, elem)
            fx.copy(
                tr_atom, fx.make_view(base + fx.Int32(off), fx.make_layout(4, 1)), frag
            )
            return Vec(frag.load())

        c_frag = fx.make_rmem_tensor(ACC, fx.Float32)

        def make_mfma(k):
            # MxMxk: a lane feeds M * k // 64 contiguous A / B elements.
            mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(M, M, k, elem))
            a_frag = fx.make_rmem_tensor(M * k // WAVE, elem)
            b_frag = fx.make_rmem_tensor(M * k // WAVE, elem)

            def call(a, b, c):
                a_frag.store(Vec(a))
                b_frag.store(Vec(b))
                c_frag.store(Vec(c))
                fx.mma_atom_call(mma_atom, c_frag, a_frag, b_frag, c_frag)
                return Vec(c_frag.load())

            return call

        mfma = {k: make_mfma(k) for k in sorted({KD} | {w for _, w in QK_STEPS})}

        tid = fx.Int32(gpu.thread_idx.x)
        # Consecutive workgroups are dealt round-robin to the 8 XCDs; stepping the
        # kv head fastest keeps each GQA group on one XCD, sharing K/V in its L2.
        head_pos = fx.Int32(gpu.block_idx.x)
        if const_expr(num_splits > 1):
            split = head_pos // num_heads
            head_pos = head_pos % num_heads
        head = (head_pos % num_kv_heads) * GROUP + head_pos // num_kv_heads
        # Workgroups dispatch in x, y, z order: within a sequence, the last q tiles
        # (most keys under causal) of every head go first, the lightest ones last.
        q_tile = num_q_tiles - 1 - fx.Int32(gpu.block_idx.y)
        batch = fx.Int32(gpu.block_idx.z)
        kv_head = head // GROUP
        wave = tid // WAVE
        # Raw rocdl op: no stable uniform-value API in FlyDSL 0.5.5, and the LDS DMA's
        # destination must be wave-uniform.
        wave_u = fx.Int32(rocdl.readfirstlane(fx.Int32.ir_type, wave))
        lane = tid % WAVE
        lm = lane % M  # query row in the wave, MFMA row of A / column of B
        h = lane // M  # this lane's slice of an MFMA step's K range
        l16 = lane % 16

        def acc_row(v):
            """MFMA row held by accumulator value v of this lane, less the lane's 4h."""
            return (v // 4) * 4 * GROUPS + v % 4

        q_beg = load_i32(cuq_base, batch)
        q_len = load_i32(cuq_base, batch + 1) - q_beg
        k_beg = load_i32(cuk_base, batch)
        kv_len = load_i32(cuk_base, batch + 1) - k_beg

        q_beg = load_i32(fx.Int64(ptrtoint(PadQ)), batch)
        k_beg = load_i32(fx.Int64(ptrtoint(PadK)), batch)
        if const_expr(has_bias or has_alibi):
            pos_base = fx.Int64(ptrtoint(Pos))
        if const_expr(has_alibi):
            slope = gload(pos_base, batch * pos_stride + head, 1, fx.Float32)[0]
        score_scale = fx.Float32(softmax_scale)
        if const_expr(dropout_p > 0):
            rng_base = fx.Int64(ptrtoint(Rng))
            seed = gload(rng_base, 0, 1, fx.Int64)[0]
            offset = (
                gload(rng_base, 1, 1, fx.Int64)[0]
                + fx.Int64(batch * num_heads + head) * 64
            )
            rand_base = fx.Int64(ptrtoint(Rand))

        q0 = q_tile * BLOCK_M
        q_row = q0 + wave * M + lm
        q_ok = q_row < q_len
        if q0 < q_len:
            # Clamped so a padded row never reads past the last Q token.
            q_tok = q_beg + imin(q_row, q_len - 1)
            q_off = fx.Int64(q_tok) * fx.Int64(q_s_tok) + fx.Int64(head) * fx.Int64(
                q_s_head
            )

            def load_q(o, w):
                n = M * w // WAVE
                col = h * n + o
                if const_expr(o + w > head_dim):
                    # A zero Q fragment cancels the repeated last K chunk.
                    q_col = imin(col, fx.Int32(head_dim - n))
                    frag = gload(q_base, q_off + fx.Int64(q_col), n)
                    return Vec.from_elements(
                        [
                            (col < head_dim).select(frag[i], elem(0.0))
                            for i in range_constexpr(n)
                        ],
                        elem,
                    )
                return gload(q_base, q_off + fx.Int64(col), n)

            q_frag = [load_q(o, w) for o, w in QK_STEPS]

            # CK's bottom-right generic mask (block_masking.hpp) for this sequence:
            # row i sees keys [i + 1 - y, min(i + x, kv_len)). Causal is left < 0, right = 0.
            if const_expr(masked):
                left = fx.Int32((window_left >= 0).select(window_left, kv_len - 1))
                right = fx.Int32((window_right >= 0).select(window_right, q_len - 1))
                mx = 1 + right + kv_len - q_len
                my = 1 + left + q_len - kv_len
                x_start = q_row - my + 1
                x_end = imin(q_row + mx, kv_len)
                q_last = imin(q0 + BLOCK_M, q_len) - 1
                kv_hi = imax(imin(q_last + mx, kv_len), fx.Int32(0))
                kv_lo = imin(imax(q0 - my + 1, fx.Int32(0)), kv_hi)
                # Keys that every row of the tile sees: from the last row's window start to
                # the first row's end.
                all_lo = imax(q_last - my + 1, fx.Int32(0))
                all_hi = imax(imin(q0 + mx, kv_len), fx.Int32(0))
            else:
                kv_hi = kv_len
                kv_lo = fx.Int32(0)
                all_lo = fx.Int32(0)
                all_hi = kv_len
            tile_lo = kv_lo // BLOCK_N
            tile_hi = (kv_hi + BLOCK_N - 1) // BLOCK_N
            if const_expr(num_splits > 1):
                # Partition only the visible tiles. A short sequence may have
                # empty splits, which still write a zero sum and numerator.
                count = tile_hi - tile_lo
                tile_hi = tile_lo + count * (split + 1) // num_splits
                tile_lo = tile_lo + count * split // num_splits
            # Key tiles [full_lo, full_hi) lie inside those keys and need no mask. They run
            # first; the tiles on a mask edge (below, then above them) run after, masked.
            full_lo = imin(imax((all_lo + BLOCK_N - 1) // BLOCK_N, tile_lo), tile_hi)
            full_hi = imax(imin(all_hi // BLOCK_N, tile_hi), full_lo)
            # Append only prefix tiles strictly before the sliding window.
            # The boundary tile may contain both regions and is visited once.
            window_tiles = tile_hi - tile_lo
            n_tiles = window_tiles
            if const_expr(sink_tokens):
                prefix_tiles = imin((sink_size + BLOCK_N - 1) // BLOCK_N, tile_lo)
                n_tiles = window_tiles + prefix_tiles
            n_full = full_hi - full_lo
            n_head = full_lo - tile_lo

            def tile_at(step):
                j = step - n_full
                edge = fx.Int32((j < n_head).select(tile_lo + j, full_hi + j - n_head))
                tile = fx.Int32((step < n_full).select(full_lo + step, edge))
                if const_expr(sink_tokens):
                    tile = fx.Int32(
                        (step < window_tiles).select(tile, step - window_tiles)
                    )
                return tile

            kv_head64 = fx.Int64(kv_head)

            def kv_source(base, s_tok, s_head):
                if const_expr(kv_load == "buffer"):
                    # Rebase once per sequence and head. Each DMA then needs
                    # only a 32-bit lane offset and a shared tile offset.
                    start = fx.Int64(k_beg) * fx.Int64(s_tok) + kv_head64 * fx.Int64(
                        s_head
                    )
                    return ptr_buf_tensor(
                        base + start * 2,
                        elem,
                        unit_elems=VEC,
                        num_records_bytes=fx.Int32(kv_len * s_tok * 2),
                    )
                return base

            k_src = kv_source(k_base, k_s_tok, k_s_head)
            v_src = kv_source(v_base, v_s_tok, v_s_head)

            def issue_kv(lds_buf, base, s_tok, s_head, kv0, is_k):
                """Async DMA into LDS. The buffer bounds zero-fill rows past
                kv_len. Global loads repeat the last valid row instead."""
                chunks = K_CHUNKS if is_k else V_CHUNKS
                period = K_SWZ if is_k else V_SWZ
                rot = K_ROT if is_k else 1
                width = head_dim if is_k else head_dim_v
                # Each tile lies in one page since BLOCK_N divides page_size.
                if const_expr(page_size > 0):
                    page_id = load_i32(
                        fx.Int64(ptrtoint(Table)),
                        batch * table_stride + kv0 // page_size,
                    )
                    page_offset = fx.Int64(page_id) * fx.Int64(
                        k_page if is_k else v_page
                    )
                for i in range_constexpr(K_LOADS if is_k else V_LOADS):
                    c = tid + i * THREADS
                    r = c // chunks
                    slot = (c % chunks) ^ swz(r % period, period, rot)
                    dst = fx.make_view(
                        lds_buf + fx.Int32((wave_u * WAVE + i * THREADS) * VEC),
                        fx.make_layout(VEC, 1),
                    )
                    if const_expr(kv_load == "buffer"):
                        src = fx.slice(base, (r * (s_tok // VEC) + slot, None))
                        fx.copy(dma_atom, src, dst, soffset=fx.Int32(kv0 * s_tok))
                    else:
                        key = imax(imin(kv0 + r, kv_len - 1), fx.Int32(0))
                        col = slot * VEC
                        if const_expr(width < chunks * VEC):
                            col = imin(col, fx.Int32(width - VEC))
                        if const_expr(page_size > 0):
                            off = page_offset + fx.Int64(key % page_size) * fx.Int64(
                                s_tok
                            )
                        else:
                            off = fx.Int64(k_beg + key) * fx.Int64(s_tok)
                        off = off + kv_head64 * fx.Int64(s_head)
                        src = fx.make_view(
                            gptr(base, off + fx.Int64(col), elem, 16),
                            fx.make_layout(VEC, 1),
                        )
                        fx.copy_atom_call(dma_atom, src, dst)
                # Raw rocdl op: FlyDSL 0.5.5 has no stable wrapper for tracking LDS DMA
                # completion; wait_asyncmark(n) waits for all but the last n groups.
                rocdl.asyncmark()

            def wave_barrier():
                # Raw s_barrier: gpu.barrier's fence waits vmcnt(0), which would also drain
                # the K/V DMA still in flight. The sched_barrier keeps LDS reads below it.
                rocdl.s_barrier()
                rocdl.sched_barrier(0)

            # K read: the lane's n elements at head-dim offset o + h*n of row lm + b*M sit in
            # global chunk o/8 + h*n/8 (disjoint bits), XOR swz(row).
            k_swz = swz(lm % K_SWZ, K_SWZ, K_ROT)

            def k_off(o, n):
                if const_expr(n == VEC):
                    return (fx.Int32(o // VEC) ^ h ^ k_swz) * VEC
                return (fx.Int32(o // VEC) ^ (h // 2) ^ k_swz) * VEC + (h % 2) * n

            # ds_read_b64_tr_b16 within a 16-lane group: lane l16 addresses row R + l16 // 4,
            # cols C + 4 * (l16 % 4) + [0..3], and receives col C + l16 of rows R + [0..3].
            # Here R = key base + 4h and C = the group's 16 of this wave's M V^T rows, so the
            # lane reads row key_base + y, half v_half of global chunk dt*M/8 + v_chunk.
            y = h * 4 + l16 // 4
            v_chunk = (lm // 16) * 2 + (l16 % 4) // 2
            v_half = (l16 % 4) % 2 * 4
            v_swz = swz(y % V_SWZ, V_SWZ)

            neg_inf = fx.Float32(float("-inf"))
            f_zero = fx.Float32(0.0)
            zero_acc = Vec.filled(ACC, 0.0, fx.Float32)
            c_scale = fx.Float32(SCALE_LOG2E)
            width = fx.Int32(WAVE)

            def row_reduce(x, op):
                for sh in RED_SHIFTS:
                    x = op(x, x.shuffle_xor(fx.Int32(sh), width))
                return x

            # A learned sink is one more logit in the softmax denominator, with no value:
            # the running max starts at it and l at exp(0) = 1 (counted on one lane of those
            # that share a row). A -inf sink then drops out at the first rescale.
            if const_expr(has_sink):
                m_init = fx.Float32(
                    gload(sink_base, head, 1, fx.Float32)[0]
                ) * fx.Float32(LOG2E)
                l_init = fx.Float32((h == 0).select(fx.Float32(1.0), f_zero))
            else:
                m_init = neg_inf
                l_init = f_zero

            # No key tile at all (kv_len may be 0): nothing to load, the loops do not run.
            if n_tiles > 0:
                issue_kv(
                    k_lds,
                    k_src,
                    k_s_tok,
                    k_s_head,
                    tile_at(fx.Int32(0)) * BLOCK_N,
                    True,
                )

            def v_tr_off(dt, c, part):
                f = c * LANE_K + part * 4
                kb = (f // ACC) * M + (f % ACC) // 4 * 4 * GROUPS
                # swz is linear over XOR, and kb carries no bits of y below SWZ.
                assert (kb % V_SWZ) % min(V_SWZ, 4 * GROUPS) == 0
                chunk = (
                    (v_chunk + dt * M // VEC) ^ fx.Int32(swz(kb % V_SWZ, V_SWZ)) ^ v_swz
                )
                return (kb + y) * DV + chunk * VEC + v_half

            def draw_random(kv0):
                # CK's reference_batched_dropout_randval maps one Philox
                # counter to 16 rows of a column of a 32x32 score tile.
                # Transpose these bytes in shared memory for S^T.
                for draw in range_constexpr(RAND_WORDS // (4 * THREADS)):
                    tile = wave + draw * NUM_WAVES
                    row = tile // (BLOCK_N // 32) * 32
                    col = tile % (BLOCK_N // 32) * 32
                    counter = fx.Uint64(offset + fx.Int64(lane))
                    words = fx.random.universal.philox(
                        seed,
                        fx.Uint32(counter),
                        fx.Uint32(counter >> fx.Uint64(32)),
                        fx.Uint32((q0 + row) // 32),
                        fx.Uint32((kv0 + col) // 32),
                        7,
                    )
                    for i in range_constexpr(4):
                        r = row + (lane // 32) * 8 + (i // 2) * 16 + (i % 2) * 4
                        idx = (r // 4) * BLOCK_N + col + lane % 32
                        fx.make_view(
                            lds.rand.ptr + fx.Int32(idx), fx.make_layout(1, 1)
                        ).store(Vec.from_elements([words[i]], fx.Uint32))

            def dropout(p, kv0):
                keep = math.floor(255 * (1 - dropout_p))
                row = fx.Int64(head) * fx.Int64(lse_s_head) + fx.Int64(q_beg + q_row)
                result = []
                for i in range_constexpr(BLOCK_N // GROUPS):
                    k = (i // ACC) * M + h * 4 + acc_row(i % ACC)
                    idx = ((q_row - q0) // 4) * BLOCK_N + k
                    word = lds_load(lds.rand.ptr, idx, 1)[0]
                    byte = fx.Int32(
                        (word >> fx.Uint32((q_row % 4) * 8)) & fx.Uint32(255)
                    )
                    if const_expr(store_rand):  # noqa: SIM102 - staged DSL branch
                        if q_ok & (kv0 + k < kv_len):
                            gstore(
                                rand_base,
                                row * fx.Int64(max_k) + fx.Int64(kv0 + k),
                                Vec.from_elements([fx.Uint8(byte)], fx.Uint8),
                                fx.Uint8,
                            )
                    result.append(fx.Float32((byte <= keep).select(p[i], f_zero)))
                return result

            def tile_step(state, step, with_mask):
                m_old = fx.Float32(state[0])
                l_old = fx.Float32(state[1])
                o_acc = [Vec(state[2 + i]) for i in range_constexpr(D_TILES)]
                step = fx.Int32(step)
                kv0 = tile_at(step) * BLOCK_N
                # The last step reloads its own tile rather than branching around the prefetch.
                kv_next = tile_at(imin(step + 1, n_tiles - 1)) * BLOCK_N

                # K(t) has landed for every wave, and every wave is done with V(t-1).
                rocdl.wait_asyncmark(0)
                wave_barrier()
                issue_kv(v_lds, v_src, v_s_tok, v_s_head, kv0, False)

                if const_expr(dropout_p > 0):
                    draw_random(kv0)

                # S^T block b: value v of this lane is key kv0 + b*M + 4h + acc_row(v) of row q_row.
                x = []
                for b in range_constexpr(N_BLK):
                    s = zero_acc
                    for ks in range_constexpr(len(QK_STEPS)):
                        o, w = QK_STEPS[ks]
                        n = M * w // WAVE
                        k_a = lds_load(k_lds, (lm + b * M) * D + k_off(o, n), n)
                        s = mfma[w](k_a, q_frag[ks], s)
                    for v in range_constexpr(ACC):
                        key = kv0 + h * 4 + (b * M + acc_row(v))
                        xl = s[v]
                        if const_expr(FAST_CAP):
                            # Evaluate the capped logit directly in log2 units,
                            # as in batch_prefill_gfx950's CK-compatible tanh.
                            cap2 = fx.Float32(LOG2E * logits_soft_cap)
                            factor = score_scale * fx.Float32(
                                2.0 * LOG2E / logits_soft_cap
                            )
                            with fx.arith.fastmath("afn,arcp"):
                                exp = fx.Float32(fx.exp2(xl * factor, fastmath="afn"))
                                xl = cap2 - (cap2 + cap2) / (fx.Float32(1.0) + exp)
                        elif const_expr(SCALE_FIRST):
                            z = xl * score_scale
                            if const_expr(SOFT_CAP):
                                norm = z * fx.Float32(1.0 / logits_soft_cap)
                                if const_expr(softsign):
                                    z = z / (fx.Float32(1.0) + fx.absf(norm))
                                else:
                                    z = fx.Float32(logits_soft_cap) * fx.tanh(norm)
                            if const_expr(has_bias):
                                idx = fx.Int64(q_tok) * fx.Int64(pos_stride) + fx.Int64(
                                    imin(key, kv_len - 1)
                                )
                                z = z + fx.Float32(gload(pos_base, idx, 1)[0])
                            if const_expr(has_alibi):
                                # CK uses slope * key for pure causal masks,
                                # including the row constant in the returned LSE.
                                delta = q_row + kv_len - q_len - key
                                dist = imax(delta, fx.Int32(0) - delta)
                                vertical = (window_left < 0) & (window_right == 0)
                                z = z + slope * fx.Float32(
                                    vertical.select(key, fx.Int32(0) - dist)
                                )
                            xl = z * fx.Float32(LOG2E)
                        if const_expr(with_mask):
                            if const_expr(masked):
                                vis = (key >= x_start) & (key < x_end)
                                if const_expr(sink_tokens):
                                    vis = vis | (
                                        (key < sink_size)
                                        & (key < x_end)
                                        & (my < q_len)
                                        & (q_row < kv_len)
                                    )
                            else:
                                vis = key < kv_len
                            xl = vis.select(xl, neg_inf)
                        x.append(fx.Float32(xl))

                # At D256 the scheduler can put s_barrier before the last two
                # ds_read_b128 waits. Finish reading K(t) before any wave
                # overwrites it. gpu.barrier() would also drain the V DMA.
                rocdl.s_waitcnt(lgkmcnt=0)
                wave_barrier()
                issue_kv(k_lds, k_src, k_s_tok, k_s_head, kv_next, True)

                row_max = x[0]
                for i in range_constexpr(len(x) - 1):
                    row_max = row_max.maximumf(x[i + 1])
                row_max = row_reduce(row_max, lambda a, b: a.maximumf(b))
                if const_expr(not SCALE_FIRST):
                    row_max = row_max * c_scale
                m_new = m_old.maximumf(row_max)
                if const_expr(rescale_margin > 0):
                    # Keep the previous log2 origin until a weight would
                    # exceed 2^6. O and the denominator must move together.
                    # FlyDSL 0.5.5 has no wave-any wrapper for this ballot.
                    bits = rocdl.ballot(
                        fx.Int64.ir_type,
                        fx.as_ir_value(
                            m_new - m_old > fx.Float32(float(rescale_margin))
                        ),
                    )
                    update = fx.Int64(bits) != fx.Int64(0)
                    m_new = fx.Float32(update.select(m_new, m_old))
                m_use = fx.Float32((m_new == neg_inf).select(f_zero, m_new))
                alpha = fx.Float32(fx.exp2(m_old - m_use, fastmath="afn"))

                if const_expr(SCALE_FIRST):
                    e = [xi - m_use for xi in x]
                else:
                    # 2^(x * scale - m) with one fused multiply-add per score.
                    e = [fx.math.fma(xi, c_scale, f_zero - m_use) for xi in x]
                p = [fx.Float32(fx.exp2(ei, fastmath="afn")) for ei in e]
                # Rescale O here, while V(t) is still landing, not inside the PV MFMA chain.
                alpha_acc = Vec.from_elements([alpha], fx.Float32).broadcast_to(ACC)
                if const_expr(rescale_margin > 0):
                    l_new = l_old
                    if update:
                        o_acc = [o * alpha_acc for o in o_acc]
                        l_new = l_new * alpha
                else:
                    o_acc = [o * alpha_acc for o in o_acc]
                    l_new = l_old * alpha
                for pi in p:
                    l_new = l_new + pi

                if const_expr(dropout_p > 0):
                    p = dropout(p, kv0)

                # PV step c takes P values x[8c : 8c + 8]: operand slot e of this lane is the
                # key of value 8c + e, i.e. the S^T accumulator order. V must read the same keys.
                p_b = [
                    Vec.from_elements(p[c * LANE_K : (c + 1) * LANE_K], fx.Float32).to(
                        elem
                    )
                    for c in range_constexpr(PV_STEPS)
                ]

                # V(t) has landed for every wave; K(t+1) may still be in flight.
                rocdl.wait_asyncmark(1)
                wave_barrier()

                for dt in range_constexpr(D_TILES):
                    acc = o_acc[dt]
                    for c in range_constexpr(PV_STEPS):
                        parts = [
                            lds_load_tr(v_lds, v_tr_off(dt, c, part))
                            for part in range_constexpr(2)
                        ]
                        v_a = Vec.from_elements(
                            [part[r] for part in parts for r in range_constexpr(4)],
                            elem,
                        )
                        acc = mfma[KD](v_a, p_b[c], acc)
                    o_acc[dt] = acc

                return [m_new, l_new] + o_acc

            init = [m_init, l_init] + [zero_acc for _ in range_constexpr(D_TILES)]
            for step, state in range(fx.Int32(0), n_full, fx.Int32(1), init=init):
                mid = yield tile_step(state, step, False)
            init_edge = [mid[i] for i in range_constexpr(len(init))]
            for step, state in range(n_full, n_tiles, fx.Int32(1), init=init_edge):
                results = yield tile_step(state, step, True)

            # Drain the last step's redundant K reload before the workgroup exits.
            rocdl.wait_asyncmark(0)
            m_fin = fx.Float32(results[0])
            l_sum = row_reduce(fx.Float32(results[1]), lambda a, b: a + b)
            l_pos = l_sum > f_zero
            inv = fx.Float32(l_pos.select(fx.Float32(1.0) / l_sum, f_zero))
            if const_expr(dropout_p > 0):
                inv = inv * fx.Float32(1.0 / (1.0 - dropout_p))
            inv4 = Vec.from_elements([inv], fx.Float32).broadcast_to(4)

            o_off = fx.Int64(q_beg + q_row) * fx.Int64(o_s_tok) + fx.Int64(
                head
            ) * fx.Int64(o_s_head)
            if const_expr(num_splits > 1):
                row = fx.Int64(q_beg + q_row) * num_heads + fx.Int64(head)
                slot = row * num_splits + fx.Int64(split)
                o_off = slot * head_dim_v
            if q_ok:
                for dt in range_constexpr(D_TILES):
                    o_dt = Vec(results[2 + dt])
                    for q in range_constexpr(ACC // 4):
                        o4 = [o_dt[q * 4 + r] for r in range_constexpr(4)]
                        raw = Vec.from_elements(o4, fx.Float32)
                        if const_expr(num_splits == 1):
                            out = (raw * inv4).to(elem)
                        start = dt * M + acc_row(q * 4)
                        col = h * 4 + start
                        if const_expr(num_splits > 1):
                            gstore(o_base, o_off + fx.Int64(col), raw, fx.Float32)
                        elif const_expr(start + 4 * GROUPS <= head_dim_v):
                            gstore(o_base, o_off + fx.Int64(col), out)
                        elif const_expr(  # noqa: SIM102 - preserve DSL staging
                            start < head_dim_v
                        ):
                            if col < head_dim_v:
                                gstore(o_base, o_off + fx.Int64(col), out)
                if const_expr(num_splits > 1):
                    if h == 0:
                        gstore(
                            lse_base,
                            slot * 2,
                            Vec.from_elements([m_fin, l_sum], fx.Float32),
                            fx.Float32,
                        )
                elif const_expr(has_lse):  # noqa: SIM102 - preserve DSL staging
                    if h == 0:
                        lse = fx.Float32(
                            l_pos.select(
                                (
                                    m_fin
                                    + fx.log2(
                                        fx.Float32(l_pos.select(l_sum, fx.Float32(1.0)))
                                    )
                                )
                                * fx.Float32(LN2),
                                neg_inf,
                            )
                        )
                        gstore(
                            lse_base,
                            fx.Int64(head) * fx.Int64(lse_s_head)
                            + fx.Int64(q_beg + q_row),
                            Vec.from_elements([lse], fx.Float32),
                            fx.Float32,
                        )

    @flyc.kernel(known_block_size=[WAVE, 1, 1])
    def merge_kv_kernel(
        PartialO: fx.Pointer,
        Stats: fx.Pointer,
        O: fx.Pointer,
        Lse: fx.Pointer,
        o_s_tok: fx.Int32,
        o_s_head: fx.Int32,
        total_q: fx.Int32,
        CuQ: fx.Pointer,
        batch: fx.Int32,
    ):
        # One wave per packed (token, head). Keep partials unnormalized
        # in FP32 and convert to the output type only once, after merging.
        token = fx.Int64(gpu.block_idx.x)
        # Leave unused rows of an oversized packed Q allocation untouched.
        cu = fx.Int64(ptrtoint(CuQ))
        first = fx.Int64(gload(cu, 0, 1, fx.Int32)[0])
        last = fx.Int64(gload(cu, batch, 1, fx.Int32)[0])
        if (first <= token) & (token < last):
            head = fx.Int64(gpu.block_idx.y)
            slot = (token * num_heads + head) * num_splits
            cols = head_dim_v // WAVE
            col = fx.Int64(gpu.thread_idx.x) * cols
            stats = [
                gload(fx.Int64(ptrtoint(Stats)), (slot + i) * 2, 2, fx.Float32)
                for i in range_constexpr(num_splits)
            ]
            maximum = stats[0][0]
            for i in range_constexpr(1, num_splits):
                maximum = maximum.maximumf(stats[i][0])
            empty = maximum == fx.Float32(float("-inf"))
            origin = fx.Float32(empty.select(fx.Float32(0.0), maximum))
            denom = fx.Float32(0.0)
            acc = Vec.filled(cols, 0.0, fx.Float32)
            for i in range_constexpr(num_splits):
                weight = fx.Float32(fx.exp2(stats[i][0] - origin, fastmath="afn"))
                denom = denom + weight * stats[i][1]
                part = gload(
                    fx.Int64(ptrtoint(PartialO)),
                    (slot + i) * head_dim_v + col,
                    cols,
                    fx.Float32,
                )
                acc = acc + part * Vec.from_elements([weight], fx.Float32).broadcast_to(
                    cols
                )
            safe = fx.Float32(empty.select(fx.Float32(1.0), denom))
            inv = Vec.from_elements([fx.Float32(1.0) / safe], fx.Float32).broadcast_to(
                cols
            )
            o_off = token * fx.Int64(o_s_tok) + head * fx.Int64(o_s_head) + col
            gstore(fx.Int64(ptrtoint(O)), o_off, (acc * inv).to(elem))
            if const_expr(has_lse):  # noqa: SIM102 - preserve DSL staging
                if col == 0:
                    lse = (maximum + fx.log2(safe)) * fx.Float32(LN2)
                    gstore(
                        fx.Int64(ptrtoint(Lse)),
                        head * fx.Int64(total_q) + token,
                        Vec.from_elements([lse], fx.Float32),
                        fx.Float32,
                    )

    @flyc.jit
    def launch(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        Lse: fx.Pointer,
        PartialO: fx.Pointer,
        Stats: fx.Pointer,
        CuQ: fx.Pointer,
        CuK: fx.Pointer,
        Sink: fx.Pointer,
        PadQ: fx.Pointer,
        PadK: fx.Pointer,
        Pos: fx.Pointer,
        Table: fx.Pointer,
        Rng: fx.Pointer,
        Rand: fx.Pointer,
        q_s_tok: fx.Int32,
        q_s_head: fx.Int32,
        k_s_tok: fx.Int32,
        k_s_head: fx.Int32,
        v_s_tok: fx.Int32,
        v_s_head: fx.Int32,
        o_s_tok: fx.Int32,
        o_s_head: fx.Int32,
        lse_s_head: fx.Int32,
        pos_stride: fx.Int32,
        table_stride: fx.Int32,
        k_page: fx.Int32,
        v_page: fx.Int32,
        max_k: fx.Int32,
        sink_size: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        num_q_tiles: fx.Int32,
        batch: fx.Int32,
        stream: fx.Stream,
    ):
        varlen_fwd_kernel(
            Q,
            K,
            V,
            PartialO,
            Stats,
            CuQ,
            CuK,
            Sink,
            PadQ,
            PadK,
            Pos,
            Table,
            Rng,
            Rand,
            q_s_tok,
            q_s_head,
            k_s_tok,
            k_s_head,
            v_s_tok,
            v_s_head,
            o_s_tok,
            o_s_head,
            lse_s_head,
            pos_stride,
            table_stride,
            k_page,
            v_page,
            max_k,
            sink_size,
            window_left,
            window_right,
            num_q_tiles,
        ).launch(
            grid=(num_heads * num_splits, fx.Int64(num_q_tiles), fx.Int64(batch)),
            block=(THREADS, 1, 1),
            stream=stream,
        )

        if const_expr(num_splits > 1):
            merge_kv_kernel(
                PartialO, Stats, O, Lse, o_s_tok, o_s_head, lse_s_head, CuQ, batch
            ).launch(
                grid=(fx.Int64(lse_s_head), num_heads, 1),
                block=(WAVE, 1, 1),
                stream=stream,
            )

    return launch
