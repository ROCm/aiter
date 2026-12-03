# SPDX-License-Identifier: MIT
"""Naive FlyDSL batch-prefill (paged KV) forward for gfx950.

Same contract as ``aiter.mha_batch_prefill_func`` for the subset SGLang hits by
default: bf16/fp16, linear KV cache (3D ``[slots, Hk, D]`` page 1, or 4D
``[pages, page_size, Hk, D]``), SGLang 1D page table (``kv_indptr`` counts pages,
``kv_page_indices`` holds page ids), bottom-right causal, GQA.

Algorithm (deliberately simple, a baseline to optimize from):
  * one workgroup = 4 waves = block_m query rows of one (batch, head); a wave owns
    M = block_m / 4 rows and runs MxM MFMAs (16x16x32 for M=16, 32x32x16 for M=32);
  * per block_n-key tile, K and V rows are gathered through the page table straight
    into LDS by async DMA (one buffer each): V(t) streams in under QK(t) and the
    softmax, K(t+1) under the softmax and PV(t);
  * S^T = K Q^T and O^T = V^T P^T, so each lane holds the scores / output of
    exactly one query row (lane % M) and the softmax state never moves between
    lanes except for the row max / sum over the 64 / M lanes sharing a row;
  * online softmax in base 2.
"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import as_ir_value, const_expr, gpu, ptrtoint, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels.tensor_shim import (
    _run_compiled,
    current_stream_arg,
    ptr_arg,
)

LOG2E = math.log2(math.e)
WAVE = 64
NUM_WAVES = 4
THREADS = NUM_WAVES * WAVE
VEC = 8  # elements per 16-byte global load / LDS DMA chunk
LANE_K = 8  # A/B operand elements per lane of gfx950 16x16x32 and 32x32x16 bf16/f16 MFMA
# Lazy rescale threshold (log2 units). At 0 a tile rescales whenever a row gets a new max,
# which is bit-identical to eager rescaling: the row's top P is exactly 1.0 in bf16. 8 is
# 1-3% faster but leaves the top P rounded while l sums it unrounded, up to 1.6x CK's error.
RESCALE_LOG2 = 0.0

_ELEM = {torch.bfloat16: fx.BFloat16, torch.float16: fx.Float16}


@functools.lru_cache(maxsize=None)
def build_batch_prefill(
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int,
    causal: bool,
    softmax_scale: float,
    dtype: torch.dtype,
    block_m: int = 128,
    block_n: int = 64,
):
    D = head_dim
    GROUP = num_heads // num_kv_heads
    PAGE = page_size
    elem = _ELEM[dtype]
    BLOCK_M, BLOCK_N = block_m, block_n
    M = BLOCK_M // NUM_WAVES  # MFMA M = N, also the query rows of one wave
    assert M in (16, 32)
    KD = 512 // M  # MFMA K
    GROUPS = WAVE // M  # lanes sharing one query row
    ACC = M * M // WAVE  # accumulator values per lane
    CHUNKS = D // VEC  # 16-byte chunks per K/V row
    SWZ = min(CHUNKS, 16)
    SWZ_BITS = SWZ.bit_length() - 1
    K_STEPS = D // KD
    D_TILES = D // M
    N_BLK = BLOCK_N // M
    PV_STEPS = BLOCK_N // KD
    LOADS_PER_THREAD = BLOCK_N * CHUNKS // THREADS
    assert BLOCK_N % KD == 0 and BLOCK_N * CHUNKS % THREADS == 0
    SCALE_LOG2E = softmax_scale * LOG2E
    RED_SHIFTS = [s for s in (16, 32) if s >= M]

    def swz(x):
        """XOR key of LDS row x (x < SWZ): x rotated left by one bit."""
        if isinstance(x, int):
            return ((x << 1) | (x >> (SWZ_BITS - 1))) & (SWZ - 1)
        return ((x << fx.Int32(1)) | (x >> fx.Int32(SWZ_BITS - 1))) & fx.Int32(SWZ - 1)

    # LDS DMA lands lane i of a wave at base + 16 * i, so K / V rows are unpadded:
    # 16-byte chunk s of row r holds global chunk s ^ swz(r % SWZ). The rotation keeps
    # the 16 rows of a K read and the 4 rows x 2 chunks of a V^T read on distinct banks.
    @fx.struct
    class SharedStorage:
        k: fx.Array[elem, BLOCK_N * D, 16]
        v: fx.Array[elem, BLOCK_N * D, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def batch_prefill_kernel(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        CuQ: fx.Pointer,
        KvIndptr: fx.Pointer,
        KvIndices: fx.Pointer,
        LastPageLen: fx.Pointer,
        q_s_tok: fx.Int32,
        q_s_head: fx.Int32,
        k_s_page: fx.Int32,
        k_s_tok: fx.Int32,
        k_s_head: fx.Int32,
        v_s_page: fx.Int32,
        v_s_tok: fx.Int32,
        v_s_head: fx.Int32,
        o_s_tok: fx.Int32,
        o_s_head: fx.Int32,
        num_q_tiles: fx.Int32,
    ):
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

        def gstore(base, off, vec):
            n = vec.numel
            view = fx.make_view(
                gptr(base, off, elem, n * elem.width // 8), fx.make_layout(n, 1)
            )
            view.store(vec)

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
        cuq_base = fx.Int64(ptrtoint(CuQ))
        indptr_base = fx.Int64(ptrtoint(KvIndptr))
        indices_base = fx.Int64(ptrtoint(KvIndices))
        last_base = fx.Int64(ptrtoint(LastPageLen))

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        k_lds = lds.k.ptr
        v_lds = lds.v.ptr

        dma_atom = fx.make_copy_atom(fx.rocdl.cdna4.GlobalLoadAsyncLDS128b(), elem)

        def lds_load(base, off, n):
            return Vec(fx.make_view(base + fx.Int32(off), fx.make_layout(n, 1)).load())

        tr_atom = fx.make_copy_atom(fx.rocdl.cdna4.LDSReadTrans16_64b(), elem)

        def lds_load_tr(base, off):
            frag = fx.make_rmem_tensor(4, elem)
            fx.copy(tr_atom, fx.make_view(base + fx.Int32(off), fx.make_layout(4, 1)), frag)
            return Vec(frag.load())

        mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(M, M, KD, elem))
        a_frag = fx.make_rmem_tensor(LANE_K, elem)
        b_frag = fx.make_rmem_tensor(LANE_K, elem)
        c_frag = fx.make_rmem_tensor(ACC, fx.Float32)

        def mfma(a, b, c):
            a_frag.store(Vec(a))
            b_frag.store(Vec(b))
            c_frag.store(Vec(c))
            fx.mma_atom_call(mma_atom, c_frag, a_frag, b_frag, c_frag)
            return Vec(c_frag.load())

        tid = fx.Int32(gpu.thread_idx.x)
        # Consecutive workgroups are dealt round-robin to the 8 XCDs; stepping the
        # kv head fastest keeps each GQA group on one XCD, sharing K/V in its L2.
        head_pos = fx.Int32(gpu.block_idx.x)
        head = (head_pos % num_kv_heads) * GROUP + head_pos // num_kv_heads
        # Workgroups dispatch in x, y, z order: within a batch, the last q tiles
        # (most keys under causal) of every head go first, the lightest ones last.
        q_tile = num_q_tiles - 1 - fx.Int32(gpu.block_idx.y)
        batch = fx.Int32(gpu.block_idx.z)
        kv_head = head // GROUP
        wave = tid // WAVE
        wave_u = fx.Int32(rocdl.readfirstlane(fx.Int32.ir_type, wave))
        lane = tid % WAVE
        lm = lane % M  # query row in the wave, MFMA row of A / column of B
        h = lane // M  # operand k slice [8h, 8h + 8)
        l16 = lane % 16

        def acc_row(v):
            """MFMA row held by accumulator value v of this lane."""
            return h * 4 + ((v // 4) * 4 * GROUPS + v % 4)

        q_beg = load_i32(cuq_base, batch)
        q_len = load_i32(cuq_base, batch + 1) - q_beg
        page_beg = load_i32(indptr_base, batch)
        num_pages = load_i32(indptr_base, batch + 1) - page_beg
        if const_expr(PAGE == 1):
            kv_len = num_pages
        else:
            kv_len = (num_pages - 1) * PAGE + load_i32(last_base, batch)
            kv_len = imax(kv_len, fx.Int32(0))

        q0 = q_tile * BLOCK_M
        q_row = q0 + wave * M + lm
        q_ok = q_row < q_len
        # Empty tiles of the max_seqlen_q grid exit before touching Q.
        if q0 < q_len:
            # Clamped so a padded row never reads past the last Q token.
            q_tok = q_beg + imin(q_row, q_len - 1)

            q_off = fx.Int64(q_tok) * fx.Int64(q_s_tok) + fx.Int64(head) * fx.Int64(q_s_head)
            q_frag = [
                gload(q_base, q_off + fx.Int64(h * LANE_K + ks * KD), LANE_K)
                for ks in range_constexpr(K_STEPS)
            ]

            # Bottom-right causal: row r sees keys [0, r + 1 + kv_len - q_len).
            if const_expr(causal):
                kv_end = imax(imin(kv_len, q0 + BLOCK_M + kv_len - q_len), fx.Int32(0))
                row_lim = imin(kv_len, q_row + 1 + kv_len - q_len)
            else:
                kv_end = kv_len
                row_lim = kv_len
            num_tiles = (kv_end + BLOCK_N - 1) // BLOCK_N

            kv_head64 = fx.Int64(kv_head)

            def load_key(kv0, i):
                """Row of this thread's i-th DMA chunk, clamped to the last key: rows past
                kv_len then hold finite data, which the mask and P = 0 discard."""
                r = (tid + i * THREADS) // CHUNKS
                return r, imax(imin(kv0 + r, kv_len - 1), fx.Int32(0))

            def load_pages(kv0):
                pages = []
                for i in range_constexpr(LOADS_PER_THREAD):
                    _, key = load_key(kv0, i)
                    idx = page_beg + key // PAGE
                    pages.append(load_i32(indices_base, (num_pages > 0).select(idx, fx.Int32(0))))
                return pages

            def issue_kv(lds_buf, base, s_page, s_tok, s_head, pages, kv0):
                for i in range_constexpr(LOADS_PER_THREAD):
                    r, key = load_key(kv0, i)
                    col = (((tid + i * THREADS) % CHUNKS) ^ swz(r % SWZ)) * VEC
                    off = fx.Int64(pages[i]) * fx.Int64(s_page) + kv_head64 * fx.Int64(s_head)
                    if const_expr(PAGE > 1):
                        off = off + fx.Int64(key % PAGE) * fx.Int64(s_tok)
                    src = fx.make_view(gptr(base, off + fx.Int64(col), elem, 16), fx.make_layout(VEC, 1))
                    dst = fx.make_view(
                        lds_buf + fx.Int32((wave_u * WAVE + i * THREADS) * VEC), fx.make_layout(VEC, 1)
                    )
                    fx.copy_atom_call(dma_atom, src, dst)
                rocdl.asyncmark()

            # K read: row lm + b*M, chunk ks*KD/8 + h (disjoint bits), XOR swz(row).
            k_lane = h ^ swz(lm % SWZ)
            # ds_read_b64_tr_b16 within a 16-lane group: lane l16 addresses row R + l16 // 4,
            # cols C + 4 * (l16 % 4) + [0..3], and receives col C + l16 of rows R + [0..3].
            # Here R = key base + 4h and C = the group's 16 of this wave's M V^T rows, so the
            # lane reads row key_base + y, chunk (dt*M/8 + v_chunk) ^ swz(row), half v_half.
            y = h * 4 + l16 // 4
            v_lane = ((lm // 16) * 2 + (l16 % 4) // 2) ^ swz(y % SWZ)
            v_half = (l16 % 4) % 2 * 4

            neg_inf = fx.Float32(float("-inf"))
            f_zero = fx.Float32(0.0)
            zero_acc = Vec.filled(ACC, 0.0, fx.Float32)
            c_scale = fx.Float32(SCALE_LOG2E)
            width = fx.Int32(WAVE)

            def row_reduce(x, op):
                for sh in RED_SHIFTS:
                    x = op(x, x.shuffle_xor(fx.Int32(sh), width))
                return x

            pages0 = load_pages(fx.Int32(0))
            issue_kv(k_lds, k_base, k_s_page, k_s_tok, k_s_head, pages0, fx.Int32(0))
            last_kv0 = (num_tiles - 1) * BLOCK_N

            def v_key_base(c, part):
                f = c * LANE_K + part * 4
                kb = (f // ACC) * M + (f % ACC) // 4 * 4 * GROUPS
                # swz is linear over XOR, and kb carries no bits of y below SWZ.
                assert (kb % SWZ) % min(SWZ, 4 * GROUPS) == 0
                return kb

            def v_tr_off(dt, c, part):
                kb = v_key_base(c, part)
                chunk = fx.Int32((dt * M // VEC) ^ swz(kb % SWZ)) ^ v_lane
                return (kb + y) * D + chunk * VEC + v_half

            @flyc.jit
            def lazy_rescale(o_in, m_in, l_in, tile_max):
                """Move the row max (and rescale O, l) only when some row of the wave sees a
                tile max above it by more than RESCALE_LOG2, so P stays below 2**RESCALE_LOG2;
                a tile that raises no row's max skips the O rescale entirely."""
                # Raw rocdl op: no stable wave-vote API in FlyDSL 0.5.5 (gpu has no ballot);
                # the result feeds a scalar branch.
                grow = rocdl.ballot(T.i64, as_ir_value(tile_max > m_in + fx.Float32(RESCALE_LOG2)))
                o_out = [as_ir_value(o) for o in o_in]
                m_out = as_ir_value(m_in)
                l_out = as_ir_value(l_in)
                if fx.Int64(grow) == fx.Int64(0):
                    pass
                else:
                    m_new = m_in.maximumf(tile_max)
                    m_ref = fx.Float32((m_new == neg_inf).select(f_zero, m_new))
                    alpha = fx.Float32(fx.exp2(m_in - m_ref, fastmath="afn"))
                    alpha_acc = Vec.from_elements([alpha], fx.Float32).broadcast_to(ACC)
                    o_out = [as_ir_value(Vec(o) * alpha_acc) for o in o_in]
                    m_out = as_ir_value(m_new)
                    l_out = as_ir_value(l_in * alpha)
                return o_out, m_out, l_out

            def tile_step(state, t, masked):
                m_old = fx.Float32(state[0])
                l_old = fx.Float32(state[1])
                o_acc = [Vec(state[2 + i]) for i in range_constexpr(D_TILES)]
                pages = [fx.Int32(state[2 + D_TILES + i]) for i in range_constexpr(LOADS_PER_THREAD)]
                kv0 = fx.Int32(t) * BLOCK_N
                # The last trip reloads its own tile rather than branching around the prefetch.
                kv_next = imin(kv0 + BLOCK_N, last_kv0)

                # K(t) has landed for every wave, and every wave is done with V(t-1).
                rocdl.wait_asyncmark(0)
                rocdl.s_barrier()
                rocdl.sched_barrier(0)
                pages_next = load_pages(kv_next)
                issue_kv(v_lds, v_base, v_s_page, v_s_tok, v_s_head, pages, kv0)

                # S^T block b: value v of this lane is key kv0 + b*M + acc_row(v) of row q_row.
                x = []
                for b in range_constexpr(N_BLK):
                    s = zero_acc
                    for ks in range_constexpr(K_STEPS):
                        k_chunk = fx.Int32(ks * (KD // VEC)) ^ k_lane
                        k_a = lds_load(k_lds, (lm + b * M) * D + k_chunk * VEC, LANE_K)
                        s = mfma(k_a, q_frag[ks], s)
                    for v in range_constexpr(ACC):
                        if const_expr(masked):
                            key = kv0 + acc_row(v) + b * M
                            x.append(fx.Float32((key < row_lim).select(s[v], neg_inf)))
                        else:
                            x.append(fx.Float32(s[v]))

                # Every wave is done reading K(t): stream K(t+1) under the softmax and PV.
                rocdl.s_barrier()
                rocdl.sched_barrier(0)
                issue_kv(k_lds, k_base, k_s_page, k_s_tok, k_s_head, pages_next, kv_next)

                # The max is taken on raw scores; the scale (> 0) folds into the exp2 FMA.
                tile_max = x[0]
                for i in range_constexpr(len(x) - 1):
                    tile_max = tile_max.maximumf(x[i + 1])
                tile_max = row_reduce(tile_max, lambda a, b: a.maximumf(b)) * c_scale
                o_out, m_out, l_out = lazy_rescale(o_acc, m_old, l_old, tile_max)
                o_acc = [Vec(o) for o in o_out]
                m_new = fx.Float32(m_out)
                l_new = fx.Float32(l_out)
                neg_m = f_zero - fx.Float32((m_new == neg_inf).select(f_zero, m_new))

                p = [
                    fx.Float32(fx.exp2(fx.math.fma(xi, c_scale, neg_m), fastmath="afn"))
                    for xi in x
                ]
                for pi in p:
                    l_new = l_new + pi

                # PV step c takes P values x[8c : 8c + 8]: operand slot e of this lane is the
                # key of value 8c + e, i.e. the S^T accumulator order. V must read the same keys.
                p_b = [
                    Vec.from_elements(p[c * LANE_K : (c + 1) * LANE_K], fx.Float32).to(elem)
                    for c in range_constexpr(PV_STEPS)
                ]

                # V(t) has landed for every wave; K(t+1) may still be in flight.
                rocdl.wait_asyncmark(1)
                rocdl.s_barrier()
                rocdl.sched_barrier(0)

                for dt in range_constexpr(D_TILES):
                    acc = o_acc[dt]
                    for c in range_constexpr(PV_STEPS):
                        parts = [
                            lds_load_tr(v_lds, v_tr_off(dt, c, part))
                            for part in range_constexpr(2)
                        ]
                        v_a = Vec.from_elements(
                            [part[r] for part in parts for r in range_constexpr(4)], elem
                        )
                        acc = mfma(v_a, p_b[c], acc)
                    o_acc[dt] = acc
                return [m_new, l_new] + o_acc + pages_next

            # Tiles every row of the workgroup sees whole (all keys below the first row's
            # limit) skip the mask; the causal diagonal and the kv_len tail run second.
            if const_expr(causal):
                lim0 = imax(imin(kv_len, q0 + 1 + kv_len - q_len), fx.Int32(0))
            else:
                lim0 = kv_len
            n_full = imin(lim0 // BLOCK_N, num_tiles)

            init = [neg_inf, f_zero] + [zero_acc for _ in range_constexpr(D_TILES)] + pages0
            for t, state in range(fx.Int32(0), n_full, fx.Int32(1), init=init):
                mid = yield tile_step(state, t, masked=False)
            init_masked = [mid[i] for i in range_constexpr(len(init))]
            for t, state in range(n_full, num_tiles, fx.Int32(1), init=init_masked):
                results = yield tile_step(state, t, masked=True)

            # Drain the last trip's redundant K reload before the workgroup exits.
            rocdl.wait_asyncmark(0)
            l_sum = row_reduce(fx.Float32(results[1]), lambda a, b: a + b)
            inv = fx.Float32((l_sum > f_zero).select(fx.Float32(1.0) / l_sum, f_zero))
            inv4 = Vec.from_elements([inv], fx.Float32).broadcast_to(4)

            o_off = fx.Int64(q_beg + q_row) * fx.Int64(o_s_tok) + fx.Int64(head) * fx.Int64(
                o_s_head
            )
            if q_ok:
                for dt in range_constexpr(D_TILES):
                    o_dt = Vec(results[2 + dt])
                    for q in range_constexpr(ACC // 4):
                        out = (
                            Vec.from_elements([o_dt[q * 4 + r] for r in range_constexpr(4)], fx.Float32)
                            * inv4
                        ).to(elem)
                        gstore(o_base, o_off + fx.Int64(acc_row(q * 4) + dt * M), out)

    @flyc.jit
    def launch(
        Q: fx.Pointer,
        K: fx.Pointer,
        V: fx.Pointer,
        O: fx.Pointer,
        CuQ: fx.Pointer,
        KvIndptr: fx.Pointer,
        KvIndices: fx.Pointer,
        LastPageLen: fx.Pointer,
        q_s_tok: fx.Int32,
        q_s_head: fx.Int32,
        k_s_page: fx.Int32,
        k_s_tok: fx.Int32,
        k_s_head: fx.Int32,
        v_s_page: fx.Int32,
        v_s_tok: fx.Int32,
        v_s_head: fx.Int32,
        o_s_tok: fx.Int32,
        o_s_head: fx.Int32,
        num_q_tiles: fx.Int32,
        batch: fx.Int32,
        stream: fx.Stream,
    ):
        batch_prefill_kernel(
            Q,
            K,
            V,
            O,
            CuQ,
            KvIndptr,
            KvIndices,
            LastPageLen,
            q_s_tok,
            q_s_head,
            k_s_page,
            k_s_tok,
            k_s_head,
            v_s_page,
            v_s_tok,
            v_s_head,
            o_s_tok,
            o_s_head,
            num_q_tiles,
        ).launch(
            grid=(num_heads, fx.Int64(num_q_tiles), fx.Int64(batch)),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch


@functools.lru_cache(maxsize=16)
def _num_cus(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def flydsl_batch_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_page_indices: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float | None = None,
    causal: bool = False,
    kv_last_page_lens: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    block_m: int | None = None,
    block_n: int | None = None,
) -> torch.Tensor:
    """FlyDSL counterpart of ``mha_batch_prefill_func`` (no soft cap / window / sink / LSE / fp8).

    ``block_m`` (query rows per workgroup, 64 or 128) and ``block_n`` (keys per tile)
    default to 128 x 128 for head_dim <= 128 and to 64 x 64 for head_dim 256 or for
    grids too small to fill the GPU at 128 rows.
    """
    if q.dtype not in _ELEM or k.dtype != q.dtype or v.dtype != q.dtype:
        raise NotImplementedError(f"dtype {q.dtype}/{k.dtype}/{v.dtype} not supported")
    if q.dim() != 3:
        raise ValueError("q must be [total_q, num_heads, head_dim]")
    if k.dim() == 4 and k.size(1) == 1:
        k, v = k.squeeze(1), v.squeeze(1)
    if k.dim() == 3:
        page_size = 1
        k_strides = (k.stride(0), 0, k.stride(1))
        v_strides = (v.stride(0), 0, v.stride(1))
    elif k.dim() == 4:
        page_size = k.size(1)
        k_strides = (k.stride(0), k.stride(1), k.stride(2))
        v_strides = (v.stride(0), v.stride(1), v.stride(2))
    else:
        raise NotImplementedError("only linear KV layouts (3D / 4D) are supported")
    total_q, num_heads, head_dim = q.shape
    num_kv_heads = k.size(-2)
    if k.size(-1) != head_dim or v.size(-1) != head_dim:
        raise NotImplementedError("head_dim_v != head_dim not supported")
    if head_dim not in (64, 128, 256):
        raise NotImplementedError(f"head_dim {head_dim} not supported")
    if num_heads % num_kv_heads:
        raise ValueError("num_heads must be a multiple of num_kv_heads")
    if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        raise ValueError("q/k/v need a contiguous last dimension")
    # The kernel issues 16-byte Q/K/V and 8-byte O vector accesses.
    if any(s % LANE_K for s in q.stride()[:2]) or any(s % 8 for s in k_strides + v_strides):
        raise ValueError(f"q strides must be multiples of {LANE_K} and k/v strides of 8 elements")
    if page_size > 1 and kv_last_page_lens is None:
        raise ValueError("kv_last_page_lens is required for page_size > 1")
    for name, t in (
        ("cu_seqlens_q", cu_seqlens_q),
        ("kv_indptr", kv_indptr),
        ("kv_page_indices", kv_page_indices),
    ):
        if t.dtype != torch.int32 or not t.is_contiguous():
            raise ValueError(f"{name} must be a contiguous int32 tensor")
    if softmax_scale is None:
        softmax_scale = head_dim**-0.5
    if out is None:
        out = torch.empty(
            (total_q, num_heads, head_dim), dtype=q.dtype, device=q.device
        )
    batch = cu_seqlens_q.numel() - 1
    if total_q == 0 or batch == 0:
        return out
    last = kv_last_page_lens if kv_last_page_lens is not None else kv_indptr
    if block_m is None:
        # Same switch as CK's batch prefill dispatch: fewer 128-row blocks than 80% of
        # the CUs fall back to 64-row tiles. At head_dim 256 a 128-row workgroup needs
        # 290 registers, and 64 rows is faster on every measured shape.
        blocks_128 = batch * num_heads * ((max_seqlen_q + 127) // 128)
        small = blocks_128 < 0.8 * _num_cus(q.device.index)
        block_m = 128 if head_dim <= 128 and not small else 64
    if block_n is None:
        block_n = block_m

    exe = build_batch_prefill(
        num_heads,
        num_kv_heads,
        head_dim,
        page_size,
        bool(causal),
        float(softmax_scale),
        q.dtype,
        block_m,
        block_n,
    )
    _run_compiled(
        exe,
        ptr_arg(q),
        ptr_arg(k),
        ptr_arg(v),
        ptr_arg(out),
        ptr_arg(cu_seqlens_q),
        ptr_arg(kv_indptr),
        ptr_arg(kv_page_indices),
        ptr_arg(last),
        q.stride(0),
        q.stride(1),
        *k_strides,
        *v_strides,
        out.stride(0),
        out.stride(1),
        (max_seqlen_q + block_m - 1) // block_m,
        batch,
        current_stream_arg(q.device),
    )
    return out
