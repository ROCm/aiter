# SPDX-License-Identifier: MIT
"""Naive FlyDSL varlen flash-attention forward for gfx950.

Same contract as ``aiter.flash_attn_varlen_func`` for the calls that reach CK's
``mha_varlen_fwd`` (``fmha_fwd`` group mode) on gfx950, with CK's exact semantics:

  * packed Q ``[total_q, Hq, D]`` and K/V ``[total_k, Hk, D]``, ``cu_seqlens_q`` /
    ``cu_seqlens_k``; bf16 / fp16; any head dim that is a multiple of 16 up to 256;
    GQA / MQA;
  * bottom-right causal and sliding windows (left, right), CK's per-sequence mask;
  * StreamingLLM sink tokens (``window_size[2]``) and a learned per-head sink logit
    (``sink_ptr``, gpt-oss);
  * tanh logits soft cap; LSE ``[Hq, total_q]`` fp32 (natural log); ``min_seqlen_q``.

Algorithm (deliberately simple, a baseline to optimize from), as the first batch
prefill kernel:
  * one workgroup = 4 waves = 64 query rows of one (batch, head); a wave owns 16 rows;
  * per 64-key tile: load K/V rows into LDS, barrier;
  * S^T = K Q^T and O^T = V^T P^T with 16x16x32 MFMA (one 16x16x16 step closes a
    head dim that is 16 mod 32), so each lane holds the scores / output of exactly
    one query row (lane % 16) and the softmax state never moves between lanes
    except for the 4-lane row max / sum;
  * V stays row-major in LDS; V^T operands come from transposing ds_read_b64_tr_b16;
  * online softmax in base 2, every score masked per element, no software
    pipelining, no async copies.
"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu, ptrtoint, range_constexpr
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels.tensor_shim import (
    _run_compiled,
    current_stream_arg,
    ptr_arg,
)

LOG2E = math.log2(math.e)
LN2 = math.log(2.0)
WAVE = 64
NUM_WAVES = 4
THREADS = NUM_WAVES * WAVE
BLOCK_M = NUM_WAVES * 16
BLOCK_N = 64
LDS_PAD = 8
VEC = 8  # elements per 16-byte global load
MFMA_K = 32  # gfx950 v_mfma_f32_16x16x32_{bf16,f16}

_ELEM = {torch.bfloat16: fx.BFloat16, torch.float16: fx.Float16}


@functools.lru_cache(maxsize=None)
def build_varlen_fwd(
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    softmax_scale: float,
    masked: bool,
    logits_soft_cap: float,
    has_sink: bool,
    has_lse: bool,
    skip_min_seqlen_q: bool,
):
    D = head_dim
    GROUP = num_heads // num_kv_heads
    elem = _ELEM[dtype]
    LDS_STRIDE = D + LDS_PAD
    # QK steps as (head-dim offset, MFMA K): 16x16x32, then one 16x16x16 when D % 32 == 16.
    QK_STEPS = [(o, MFMA_K) for o in range(0, D - D % MFMA_K, MFMA_K)]
    QK_STEPS += [(D - 16, 16)] if D % MFMA_K else []
    D_TILES = D // 16
    N_TILES = BLOCK_N // 16
    PV_STEPS = BLOCK_N // MFMA_K
    SUBS = MFMA_K // 16  # S^T sub-tiles feeding one PV MFMA
    VECS_PER_ROW = D // VEC
    TILE_VECS = BLOCK_N * VECS_PER_ROW
    LOADS_PER_THREAD = (TILE_VECS + THREADS - 1) // THREADS
    SOFT_CAP = logits_soft_cap > 0.0
    SCALE_LOG2E = softmax_scale * LOG2E

    @fx.struct
    class SharedStorage:
        k: fx.Array[elem, BLOCK_N * LDS_STRIDE, 16]
        v: fx.Array[elem, BLOCK_N * LDS_STRIDE, 16]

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
        q_s_tok: fx.Int32,
        q_s_head: fx.Int32,
        k_s_tok: fx.Int32,
        k_s_head: fx.Int32,
        v_s_tok: fx.Int32,
        v_s_head: fx.Int32,
        o_s_tok: fx.Int32,
        o_s_head: fx.Int32,
        lse_s_head: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        sink_size: fx.Int32,
        min_seqlen_q: fx.Int32,
        num_q_tiles: fx.Int32,
    ):
        def gptr(base, off, ty, align):
            pt = fx.PointerType.get(
                ty.ir_type, address_space=fx.AddressSpace.Global, alignment=align
            )
            return fx.inttoptr(pt, base + fx.Int64(off) * fx.Int64(ty.width // 8))

        def gload(base, off, n, ty=elem):
            view = fx.make_view(gptr(base, off, ty, n * ty.width // 8), fx.make_layout(n, 1))
            return Vec(view.load())

        def gstore(base, off, vec, ty=elem):
            n = vec.numel
            view = fx.make_view(gptr(base, off, ty, n * ty.width // 8), fx.make_layout(n, 1))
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
        lse_base = fx.Int64(ptrtoint(Lse))
        cuq_base = fx.Int64(ptrtoint(CuQ))
        cuk_base = fx.Int64(ptrtoint(CuK))
        sink_base = fx.Int64(ptrtoint(Sink))

        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        k_lds = lds.k.ptr
        v_lds = lds.v.ptr

        def lds_store(base, off, vec):
            fx.make_view(base + fx.Int32(off), fx.make_layout(vec.numel, 1)).store(vec)

        def lds_load(base, off, n):
            return Vec(fx.make_view(base + fx.Int32(off), fx.make_layout(n, 1)).load())

        tr_atom = fx.make_copy_atom(fx.rocdl.cdna4.LDSReadTrans16_64b(), elem)

        def lds_load_tr(base, off):
            frag = fx.make_rmem_tensor(4, elem)
            fx.copy(tr_atom, fx.make_view(base + fx.Int32(off), fx.make_layout(4, 1)), frag)
            return Vec(frag.load())

        c_frag = fx.make_rmem_tensor(4, fx.Float32)

        def make_mfma(k):
            # 16x16xk: a lane feeds k // 4 contiguous A / B elements.
            mma_atom = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, k, elem))
            a_frag = fx.make_rmem_tensor(k // 4, elem)
            b_frag = fx.make_rmem_tensor(k // 4, elem)

            def call(a, b, c):
                a_frag.store(Vec(a))
                b_frag.store(Vec(b))
                c_frag.store(Vec(c))
                fx.mma_atom_call(mma_atom, c_frag, a_frag, b_frag, c_frag)
                return Vec(c_frag.load())

            return call

        mfma = {k: make_mfma(k) for k in sorted({MFMA_K} | {w for _, w in QK_STEPS})}

        tid = fx.Int32(gpu.thread_idx.x)
        # Consecutive workgroups are dealt round-robin to the 8 XCDs; stepping the
        # kv head fastest keeps each GQA group on one XCD, sharing K/V in its L2.
        head_pos = fx.Int32(gpu.block_idx.x)
        head = (head_pos % num_kv_heads) * GROUP + head_pos // num_kv_heads
        # Workgroups dispatch in x, y, z order: within a sequence, the last q tiles
        # (most keys under causal) of every head go first, the lightest ones last.
        q_tile = num_q_tiles - 1 - fx.Int32(gpu.block_idx.y)
        batch = fx.Int32(gpu.block_idx.z)
        kv_head = head // GROUP
        wave = tid // WAVE
        lane = tid % WAVE
        l16 = lane % 16
        g = lane // 16

        q_beg = load_i32(cuq_base, batch)
        q_len = load_i32(cuq_base, batch + 1) - q_beg
        k_beg = load_i32(cuk_base, batch)
        kv_len = load_i32(cuk_base, batch + 1) - k_beg

        q0 = q_tile * BLOCK_M
        q_row = q0 + wave * 16 + l16
        q_ok = q_row < q_len
        # CK skips a sequence with seqlen_q <= min_seqlen_q: nothing is written for it.
        if const_expr(skip_min_seqlen_q):
            active = (q0 < q_len) & (q_len > min_seqlen_q)
        else:
            active = q0 < q_len
        if active:
            # Clamped so a padded row never reads past the last Q token.
            q_tok = q_beg + imin(q_row, q_len - 1)
            q_off = fx.Int64(q_tok) * fx.Int64(q_s_tok) + fx.Int64(head) * fx.Int64(q_s_head)
            q_frag = [
                gload(q_base, q_off + fx.Int64(g * (w // 4) + o), w // 4) for o, w in QK_STEPS
            ]

            # CK's bottom-right generic mask (block_masking.hpp) for this sequence:
            # row i sees keys [i + 1 - y, min(i + x, kv_len)), plus the first sink_size
            # keys when they are not in the row's future, the window does not already
            # span the whole sequence, and i < kv_len. Causal is left < 0, right = 0.
            if const_expr(masked):
                left = fx.Int32((window_left >= 0).select(window_left, kv_len - 1))
                right = fx.Int32((window_right >= 0).select(window_right, q_len - 1))
                mx = 1 + right + kv_len - q_len
                my = 1 + left + q_len - kv_len
                x_start = q_row - my + 1
                x_end = imin(q_row + mx, kv_len)
                sink_on = (my < q_len) & (q_row < kv_len)
                q_last = imin(q0 + BLOCK_M, q_len) - 1
                kv_hi = imax(imin(q_last + mx, kv_len), fx.Int32(0))
                kv_lo = fx.Int32((sink_size > 0).select(fx.Int32(0), imax(q0 - my + 1, fx.Int32(0))))
                kv_lo = imin(kv_lo, kv_hi)
            else:
                kv_hi = kv_len
                kv_lo = fx.Int32(0)
            tile_lo = kv_lo // BLOCK_N
            tile_hi = (kv_hi + BLOCK_N - 1) // BLOCK_N

            kv_head64 = fx.Int64(kv_head)

            def load_kv_tile(kv0):
                for i in range_constexpr(LOADS_PER_THREAD):
                    c = tid + i * THREADS
                    r = c // VECS_PER_ROW
                    col = (c % VECS_PER_ROW) * VEC
                    key = kv0 + r
                    key_ok = key < kv_len
                    if const_expr(TILE_VECS % THREADS != 0):
                        key_ok = key_ok & (c < TILE_VECS)
                    tok = fx.Int64(k_beg + fx.Int32(key_ok.select(key, fx.Int32(0))))
                    k_off = tok * fx.Int64(k_s_tok) + kv_head64 * fx.Int64(k_s_head) + fx.Int64(col)
                    v_off = tok * fx.Int64(v_s_tok) + kv_head64 * fx.Int64(v_s_head) + fx.Int64(col)
                    zero = Vec.filled(VEC, 0.0, elem)
                    k_vec = key_ok.select(gload(k_base, k_off, VEC), zero)
                    v_vec = key_ok.select(gload(v_base, v_off, VEC), zero)
                    dst = r * LDS_STRIDE + col
                    if const_expr(TILE_VECS % THREADS != 0):
                        # Chunks past the tile land in row 0's padding, which nothing reads.
                        dst = fx.Int32((c < TILE_VECS).select(dst, fx.Int32(D)))
                    lds_store(k_lds, dst, k_vec)
                    lds_store(v_lds, dst, v_vec)

            # ds_read_b64_tr_b16 within a 16-lane group: lane l16 addresses row 4g + l16 // 4,
            # cols 4 * (l16 % 4) + [0..3], and receives col l16 of rows 4g + [0..3].
            tr_off = (g * 4 + l16 // 4) * LDS_STRIDE + (l16 % 4) * 4

            neg_inf = fx.Float32(float("-inf"))
            f_zero = fx.Float32(0.0)
            zero4 = Vec.filled(4, 0.0, fx.Float32)
            c_scale = fx.Float32(SCALE_LOG2E)
            sh16 = fx.Int32(16)
            sh32 = fx.Int32(32)
            width = fx.Int32(WAVE)

            # A learned sink is one more logit in the softmax denominator, with no value:
            # the running max starts at it and l at exp(0) = 1 (counted on one lane of the 4
            # that share a row). A -inf sink then drops out at the first rescale.
            if const_expr(has_sink):
                m_init = fx.Float32(gload(sink_base, head, 1, fx.Float32)[0]) * fx.Float32(LOG2E)
                l_init = fx.Float32((g == 0).select(fx.Float32(1.0), f_zero))
            else:
                m_init = neg_inf
                l_init = f_zero

            init = [m_init, l_init] + [zero4 for _ in range_constexpr(D_TILES)]
            for t, state in range(tile_lo, tile_hi, fx.Int32(1), init=init):
                m_old = fx.Float32(state[0])
                l_old = fx.Float32(state[1])
                o_acc = [Vec(state[2 + i]) for i in range_constexpr(D_TILES)]
                kv0 = fx.Int32(t) * BLOCK_N

                gpu.barrier()
                load_kv_tile(kv0)
                gpu.barrier()

                # S^T tile j: lane holds keys kv0 + j*16 + g*4 + [0..3] of row q_row.
                x = []
                for j in range_constexpr(N_TILES):
                    s = zero4
                    for ks in range_constexpr(len(QK_STEPS)):
                        o, w = QK_STEPS[ks]
                        k_row = (l16 + j * 16) * LDS_STRIDE
                        k_a = lds_load(k_lds, k_row + g * (w // 4) + o, w // 4)
                        s = mfma[w](k_a, q_frag[ks], s)
                    for i in range_constexpr(4):
                        key = kv0 + g * 4 + (j * 16 + i)
                        if const_expr(SOFT_CAP):
                            z = fx.Float32(logits_soft_cap) * fx.tanh(
                                s[i] * fx.Float32(softmax_scale / logits_soft_cap)
                            )
                            xl = z * fx.Float32(LOG2E)
                        else:
                            xl = s[i] * c_scale
                        if const_expr(masked):
                            vis = (key >= x_start) & (key < x_end)
                            vis = vis | ((key < sink_size) & (key < q_row + mx) & sink_on)
                        else:
                            vis = key < kv_len
                        x.append(fx.Float32(vis.select(xl, neg_inf)))

                row_max = x[0]
                for i in range_constexpr(len(x) - 1):
                    row_max = row_max.maximumf(x[i + 1])
                row_max = row_max.maximumf(row_max.shuffle_xor(sh16, width))
                row_max = row_max.maximumf(row_max.shuffle_xor(sh32, width))
                m_new = m_old.maximumf(row_max)
                m_use = fx.Float32((m_new == neg_inf).select(f_zero, m_new))
                alpha = fx.Float32(fx.exp2(m_old - m_use, fastmath="afn"))

                p = [fx.Float32(fx.exp2(xi - m_use, fastmath="afn")) for xi in x]
                l_new = l_old * alpha
                for pi in p:
                    l_new = l_new + pi
                alpha4 = Vec.from_elements([alpha], fx.Float32).broadcast_to(4)

                # PV step c: operand slot s*4 + r of lane group g is key c*MFMA_K + s*16 + g*4 + r,
                # i.e. the S^T accumulator order. P and V must use this same key order.
                p_b = [
                    Vec.from_elements(p[c * SUBS * 4 : (c + 1) * SUBS * 4], fx.Float32).to(elem)
                    for c in range_constexpr(PV_STEPS)
                ]
                for dt in range_constexpr(D_TILES):
                    acc = o_acc[dt] * alpha4
                    for c in range_constexpr(PV_STEPS):
                        parts = [
                            lds_load_tr(
                                v_lds, tr_off + (c * MFMA_K + s * 16) * LDS_STRIDE + dt * 16
                            )
                            for s in range_constexpr(SUBS)
                        ]
                        v_a = Vec.from_elements(
                            [part[r] for part in parts for r in range_constexpr(4)], elem
                        )
                        acc = mfma[MFMA_K](v_a, p_b[c], acc)
                    o_acc[dt] = acc

                results = yield [m_new, l_new] + o_acc

            m_fin = fx.Float32(results[0])
            l_sum = fx.Float32(results[1])
            l_sum = l_sum + l_sum.shuffle_xor(sh16, width)
            l_sum = l_sum + l_sum.shuffle_xor(sh32, width)
            l_pos = l_sum > f_zero
            inv = fx.Float32(l_pos.select(fx.Float32(1.0) / l_sum, f_zero))
            inv4 = Vec.from_elements([inv], fx.Float32).broadcast_to(4)

            o_off = fx.Int64(q_beg + q_row) * fx.Int64(o_s_tok) + fx.Int64(head) * fx.Int64(
                o_s_head
            )
            if q_ok:
                for dt in range_constexpr(D_TILES):
                    out = (Vec(results[2 + dt]) * inv4).to(elem)
                    gstore(o_base, o_off + fx.Int64(g * 4 + dt * 16), out)
                if const_expr(has_lse):
                    if g == 0:
                        lse = fx.Float32(
                            l_pos.select(
                                (m_fin + fx.log2(fx.Float32(l_pos.select(l_sum, fx.Float32(1.0)))))
                                * fx.Float32(LN2),
                                neg_inf,
                            )
                        )
                        gstore(
                            lse_base,
                            fx.Int64(head) * fx.Int64(lse_s_head) + fx.Int64(q_beg + q_row),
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
        CuQ: fx.Pointer,
        CuK: fx.Pointer,
        Sink: fx.Pointer,
        q_s_tok: fx.Int32,
        q_s_head: fx.Int32,
        k_s_tok: fx.Int32,
        k_s_head: fx.Int32,
        v_s_tok: fx.Int32,
        v_s_head: fx.Int32,
        o_s_tok: fx.Int32,
        o_s_head: fx.Int32,
        lse_s_head: fx.Int32,
        window_left: fx.Int32,
        window_right: fx.Int32,
        sink_size: fx.Int32,
        min_seqlen_q: fx.Int32,
        num_q_tiles: fx.Int32,
        batch: fx.Int32,
        stream: fx.Stream,
    ):
        varlen_fwd_kernel(
            Q,
            K,
            V,
            O,
            Lse,
            CuQ,
            CuK,
            Sink,
            q_s_tok,
            q_s_head,
            k_s_tok,
            k_s_head,
            v_s_tok,
            v_s_head,
            o_s_tok,
            o_s_head,
            lse_s_head,
            window_left,
            window_right,
            sink_size,
            min_seqlen_q,
            num_q_tiles,
        ).launch(
            grid=(num_heads, fx.Int64(num_q_tiles), fx.Int64(batch)),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch


def flydsl_flash_attn_varlen_func(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    min_seqlen_q=0,
    dropout_p=0.0,
    softmax_scale=None,
    logits_soft_cap=0.0,
    causal=False,
    window_size=(-1, -1, 0),
    bias=None,
    alibi_slopes=None,
    deterministic=False,
    return_lse=False,
    return_attn_probs=False,
    how_v3_bf16_cvt=1,
    block_table=None,
    out=None,
    cu_seqlens_q_padded=None,
    cu_seqlens_k_padded=None,
    sink_ptr=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
):
    """FlyDSL counterpart of ``flash_attn_varlen_func`` on its CK path (forward only).

    Same arguments and return convention: ``out``, or ``(out, softmax_lse)`` when
    ``return_lse``. Not implemented yet (raises): dropout, bias, alibi, paged KV
    (``block_table``), ``cu_seqlens_*_padded``, fp8 / descales, ``hd_v != hd_q``,
    head dims that are not a multiple of 16 or exceed 256.
    """
    if dropout_p > 0.0 or return_attn_probs:
        raise NotImplementedError("dropout is not supported")
    if bias is not None or alibi_slopes is not None:
        raise NotImplementedError("bias / alibi are not supported")
    if block_table is not None:
        raise NotImplementedError("paged KV (block_table) is not supported")
    if cu_seqlens_q_padded is not None or cu_seqlens_k_padded is not None:
        raise NotImplementedError("cu_seqlens_*_padded are not supported")
    if any(d is not None for d in (q_descale, k_descale, v_descale)):
        raise NotImplementedError("fp8 descales are not supported")
    if q.dtype not in _ELEM or k.dtype != q.dtype or v.dtype != q.dtype:
        raise NotImplementedError(f"dtype {q.dtype}/{k.dtype}/{v.dtype} not supported")
    if q.dim() != 3 or k.dim() != 3 or v.dim() != 3:
        raise ValueError("q/k/v must be [total, heads, head_dim]")
    total_q, num_heads, head_dim = q.shape
    num_kv_heads = k.size(1)
    if k.size(-1) != head_dim or v.size(-1) != head_dim:
        raise NotImplementedError("head_dim_v != head_dim not supported")
    if head_dim % 16 or head_dim > 256:
        raise NotImplementedError(f"head_dim {head_dim} not supported")
    if num_heads % num_kv_heads:
        raise ValueError("num_heads must be a multiple of num_kv_heads")
    if q.stride(-1) != 1 or k.stride(-1) != 1 or v.stride(-1) != 1:
        raise ValueError("q/k/v need a contiguous last dimension")
    # The kernel issues 16-byte Q/K/V and 8-byte O vector accesses.
    if any(s % 8 for s in q.stride()[:2] + k.stride()[:2] + v.stride()[:2]):
        raise ValueError("q/k/v strides must be multiples of 8 elements")
    for name, t in (("cu_seqlens_q", cu_seqlens_q), ("cu_seqlens_k", cu_seqlens_k)):
        if t.dtype != torch.int32 or not t.is_contiguous():
            raise ValueError(f"{name} must be a contiguous int32 tensor")
    if softmax_scale is None:
        softmax_scale = head_dim**-0.5

    # Window normalization of _flash_attn_varlen_forward and the CK host code.
    left, right = int(window_size[0]), int(window_size[1])
    sink_size = int(window_size[2]) if len(window_size) > 2 else 0
    left = -1 if left < 0 or left >= max_seqlen_k else left
    right = -1 if right < 0 or right >= max_seqlen_k else right
    sink_size = 0 if sink_size >= max_seqlen_k else sink_size
    if max_seqlen_q == 1:
        causal = False
    if causal:
        right = 0
    masked = causal or left >= 0 or right >= 0
    if not masked:
        sink_size = 0
    if sink_ptr is not None and sink_ptr.dtype != torch.float32:
        sink_ptr = sink_ptr.to(torch.float32)

    if out is None:
        out = torch.empty((total_q, num_heads, head_dim), dtype=q.dtype, device=q.device)
    lse = torch.empty(
        (num_heads, total_q) if return_lse else (0,), dtype=torch.float32, device=q.device
    )
    batch = cu_seqlens_q.numel() - 1
    if max_seqlen_k <= 0:
        # CK's host code: no keys at all writes zeros and an LSE of +inf.
        out.zero_()
        lse.fill_(float("inf"))
    elif total_q > 0 and batch > 0:
        exe = build_varlen_fwd(
            num_heads,
            num_kv_heads,
            head_dim,
            q.dtype,
            float(softmax_scale),
            bool(masked),
            float(max(logits_soft_cap, 0.0)),
            sink_ptr is not None,
            bool(return_lse),
            min_seqlen_q != 0,
        )
        _run_compiled(
            exe,
            ptr_arg(q),
            ptr_arg(k),
            ptr_arg(v),
            ptr_arg(out),
            ptr_arg(lse if return_lse else out),
            ptr_arg(cu_seqlens_q),
            ptr_arg(cu_seqlens_k),
            ptr_arg(sink_ptr if sink_ptr is not None else cu_seqlens_q),
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            v.stride(0),
            v.stride(1),
            out.stride(0),
            out.stride(1),
            lse.stride(0) if return_lse else 0,
            left,
            right,
            sink_size,
            int(min_seqlen_q),
            (max_seqlen_q + BLOCK_M - 1) // BLOCK_M,
            batch,
            current_stream_arg(q.device),
        )
    return (out, lse) if return_lse else out
