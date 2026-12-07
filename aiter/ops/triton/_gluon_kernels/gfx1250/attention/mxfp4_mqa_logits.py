from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton._gluon_kernels.gfx1250.attention.fp8_mqa_logits import (
    _bases3,
    _fp32_leaves,
    _head_sum_fp32,
    _iota3,
)
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_gluon_mxfp4_paged_mqa_logits_kernel_repr = make_kernel_repr(
    "_gluon_mxfp4_paged_mqa_logits_kernel",
    ["NEXT_N", "CTX_PER_ROW", "PAGE", "BM", "NUM_WARPS", "SUB_N", "NUM_BUFFERS"],
)


@gluon.jit
def _page_descs(kv_ptr, page, stride_blk, PAGE: gl.constexpr, k_sl, s_sl):
    """TDM descriptors of one cache page: PAGE x 64 e2m1 bytes, then PAGE x 4 e8m0."""
    base = kv_ptr + page.to(gl.int64) * stride_blk
    k_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=base,
        shape=(PAGE, 64),
        strides=(64, 1),
        block_shape=(PAGE, 64),
        layout=k_sl,
    )
    s_desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
        base=base + PAGE * 64,
        shape=(PAGE, 4),
        strides=(4, 1),
        block_shape=(PAGE, 4),
        layout=s_sl,
    )
    return k_desc, s_desc


@gluon.jit(repr=_gluon_mxfp4_paged_mqa_logits_kernel_repr)
def _gluon_mxfp4_paged_mqa_logits_kernel(
    q_ptr,  # uint8 packed e2m1 [B, NEXT_N, 32, 64], contiguous per request
    kv_ptr,  # uint8 block-flat cache [num_blocks, PAGE * 68]: e2m1 bytes, then e8m0
    weights_ptr,  # fp32 [B * NEXT_N, 32], contiguous
    ctx_ptr,  # int32 [B], or [B * NEXT_N] with CTX_PER_ROW
    block_tables_ptr,  # int32 [B, max_blocks]
    logits_ptr,  # fp32 [B * NEXT_N, max_model_len]
    q_scale_ptr,  # uint8 e8m0 [B * NEXT_N, 32, 4]
    stride_q_b: gl.int32,
    stride_blk: gl.int32,  # bytes per cache page
    stride_bt: gl.int32,
    stride_logits: gl.int32,
    max_blocks: gl.int32,
    num_blocks: gl.int32,
    max_model_len: gl.int32,
    num_kv_splits: gl.int32,
    NEXT_N: gl.constexpr,
    CTX_PER_ROW: gl.constexpr,
    PAGE: gl.constexpr,  # cache page = one TDM tile
    BM: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    SUB_N: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
):
    """Paged MXFP4 decode logits: request b's NEXT_N rows over the s-th share of its pages."""
    H: gl.constexpr = 32
    D: gl.constexpr = 64  # e2m1 bytes per key
    NB: gl.constexpr = NUM_BUFFERS
    NW: gl.constexpr = NUM_WARPS
    MW: gl.constexpr = BM * H
    mma: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=False,
        instr_shape=[16, 16, 128],
        rank=3,
        warp_bases=_bases3(NW, 1, 0),
        reg_bases=_bases3(MW // 16, 1, 1) + _bases3(SUB_N // 16, 1, 2),
    )
    op: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=False,
        instr_shape=[16, 16, 64],
        rank=3,
        warp_bases=_bases3(NW, 1, 0),
        reg_bases=_bases3(MW // 16, 1, 1) + _bases3(SUB_N // 16, 1, 2),
    )
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=op, k_width=16)
    k_l: gl.constexpr = gl.SliceLayout(0, dot_b)
    sc_b: gl.constexpr = gl.amd.gfx1250.get_wmma_scale_layout(dot_b, [NW, SUB_N, 4])
    ks_l: gl.constexpr = gl.SliceLayout(0, sc_b)

    b = gl.program_id(0)
    pid_s = gl.program_id(1)
    # page ids of steps c * 32 + lane, a chunk per lane vector: loaded a chunk ahead
    bt_row = block_tables_ptr + b.to(gl.int64) * stride_bt
    id_l: gl.constexpr = gl.BlockedLayout([1], [32], [NW], [0])
    lane = gl.arange(0, 32, layout=id_l)
    t = gl.minimum(pid_s + lane * num_kv_splits, max_blocks - 1)
    id_cur = gl.load(bt_row + t)
    t = gl.minimum(pid_s + (lane + 32) * num_kv_splits, max_blocks - 1)
    id_nxt = gl.load(bt_row + t)
    # Q [NW, BM * 32, 64] (WMMA A), its e8m0 scales and the weights; padding rows repeat
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=op, k_width=16)
    q_m = _iota3(MW, dot_a, 1)
    q_n = gl.minimum(_iota3(NW, dot_a, 0) * BM + q_m // H, NEXT_N - 1)
    q_off = b.to(gl.int64) * stride_q_b + (q_n * H + q_m % H) * D
    mfma_q = gl.load(q_ptr + q_off + _iota3(D, dot_a, 2))
    sc_a: gl.constexpr = gl.amd.gfx1250.get_wmma_scale_layout(dot_a, [NW, MW, 4])
    s_m = _iota3(MW, sc_a, 1)
    s_n = gl.minimum(_iota3(NW, sc_a, 0) * BM + s_m // H, NEXT_N - 1)
    s_off = ((b * NEXT_N + s_n) * H + s_m % H) * 4 + _iota3(4, sc_a, 2)
    q_sc = gl.load(q_scale_ptr + s_off)
    m_m = _iota3(MW, mma, 1)
    w_n = gl.minimum(_iota3(NW, mma, 0) * BM + m_m // H, NEXT_N - 1)
    w = gl.load(weights_ptr + (b * NEXT_N + w_n) * H + m_m % H)
    if CTX_PER_ROW:
        ctx = 0
        ctx_lo = max_model_len
        for n in gl.static_range(NEXT_N):
            c_n = gl.load(ctx_ptr + b * NEXT_N + n)
            ctx = gl.maximum(ctx, c_n)
            ctx_lo = gl.minimum(ctx_lo, c_n)
    else:
        ctx = gl.load(ctx_ptr + b)
        ctx_lo = ctx - NEXT_N + 1
    ctx = gl.minimum(gl.maximum(ctx, 0), max_model_len)
    n_tiles = gl.cdiv(ctx, PAGE)
    n_my = gl.cdiv(gl.maximum(n_tiles - pid_s, 0), num_kv_splits)

    if n_my > 0:  # splits past the context do nothing
        k_sl: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
            [[D, 16]], [PAGE, D], [1, 0]
        )
        k_smem = gl.allocate_shared_memory(gl.uint8, [NB, PAGE, D], k_sl)
        s_sl: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
        s_smem = gl.allocate_shared_memory(gl.uint8, [NB, PAGE, 4], s_sl)
        for j in gl.static_range(NB):
            page = gl.sum(gl.where(lane == j, id_cur, 0), axis=0)
            page = gl.minimum(gl.maximum(page, 0), num_blocks - 1)
            kd, sd = _page_descs(kv_ptr, page, stride_blk, PAGE, k_sl, s_sl)
            gl.amd.gfx1250.tdm.async_load(kd, [0, 0], k_smem.index(j), pred=j < n_my)
            gl.amd.gfx1250.tdm.async_load(sd, [0, 0], s_smem.index(j), pred=j < n_my)

        z = gl.zeros([NW, MW, SUB_N], gl.int32, mma)
        wl, col_r, row_r = _fp32_leaves(w, z, BM)
        row_c = gl.minimum(row_r, NEXT_N - 1)
        if CTX_PER_ROW:
            row_ctx = gl.load(ctx_ptr + b * NEXT_N + row_c)
        else:
            row_ctx = ctx - NEXT_N + row_c + 1
        kv0 = pid_s * PAGE  # keys are kv0 + cb, cb = i * S * PAGE + step offset
        # store keys [kv0 + cb + col] < row_ctx of real rows; compare the step base cb directly
        hi = gl.where(row_r < NEXT_N, gl.minimum(row_ctx, ctx), 0) - kv0 - col_r
        # steps below this base lie inside every row's context: only the padding rows masked
        cb_full = gl.minimum(ctx_lo, ctx) - kv0 - SUB_N
        real = row_r < NEXT_N
        o_base = logits_ptr + (b * NEXT_N).to(gl.int64) * stride_logits + kv0
        o_offs = row_c * stride_logits + col_r
        gl.amd.gfx1250.tdm.async_wait(2 * (NB - 1))

        k_bcast = gl.zeros([NW, D, SUB_N], gl.uint8, dot_b)
        ks_bcast = gl.zeros([NW, SUB_N, 4], gl.uint8, sc_b)
        k_cur = k_smem.index(0).slice(0, SUB_N).permute([1, 0]).load(layout=k_l)
        ks_cur = s_smem.index(0).slice(0, SUB_N).load(layout=ks_l)
        s_prev = gl.zeros([NW, MW, SUB_N], gl.float32, mma)
        cb_prev = -(1 << 30)  # the first step's epilogue stores nothing
        for i in range(n_my):
            buf = i % NB
            for sn in gl.static_range(PAGE // SUB_N):
                gl.amd.hint.sched_barrier()
                k3, _k = gl.broadcast(gl.expand_dims(k_cur, 0), k_bcast)
                ks3, _ks = gl.broadcast(gl.expand_dims(ks_cur, 0), ks_bcast)
                acc = gl.zeros([NW, MW, SUB_N], gl.float32, mma)
                s_cur = gl.amd.gfx1250.wmma_scaled(
                    mfma_q, q_sc, "e2m1", k3, ks3, "e2m1", acc
                )
                if (sn + 1) * SUB_N < PAGE:
                    k_next = k_smem.index(buf).slice((sn + 1) * SUB_N, SUB_N)
                    ks_next = s_smem.index(buf).slice((sn + 1) * SUB_N, SUB_N)
                else:
                    # page i + 1 has landed; refill this slot with page i + NB
                    gl.amd.gfx1250.tdm.async_wait(2 * (NB - 2))
                    nb = i + NB  # its id: lane nb % 32 of the current chunk
                    if nb % 32 == 0:
                        id_cur = id_nxt
                        t = gl.minimum(
                            pid_s + (nb + 32 + lane) * num_kv_splits, max_blocks - 1
                        )
                        id_nxt = gl.load(bt_row + t)
                    page = gl.sum(gl.where(lane == nb % 32, id_cur, 0), axis=0)
                    page = gl.minimum(gl.maximum(page, 0), num_blocks - 1)
                    kd, sd = _page_descs(kv_ptr, page, stride_blk, PAGE, k_sl, s_sl)
                    gl.amd.gfx1250.tdm.async_load(
                        kd, [0, 0], k_smem.index(buf), pred=i + NB < n_my
                    )
                    gl.amd.gfx1250.tdm.async_load(
                        sd, [0, 0], s_smem.index(buf), pred=i + NB < n_my
                    )
                    k_next = k_smem.index((i + 1) % NB).slice(0, SUB_N)
                    ks_next = s_smem.index((i + 1) % NB).slice(0, SUB_N)
                k_cur = k_next.permute([1, 0]).load(layout=k_l)
                ks_cur = ks_next.load(layout=ks_l)
                red = _head_sum_fp32(
                    gl.reshape(s_prev, [NW * MW, SUB_N]), wl, NW * BM, SUB_N
                )
                if (cb_prev >= 0) & (cb_prev <= cb_full):
                    gl.amd.cdna4.buffer_store(
                        red, ptr=o_base + cb_prev, offsets=o_offs, mask=real
                    )
                else:
                    st_mask = (cb_prev >= -col_r) & (cb_prev < hi)
                    gl.amd.cdna4.buffer_store(
                        red, ptr=o_base + cb_prev, offsets=o_offs, mask=st_mask
                    )
                s_prev = s_cur
                cb_prev = i * num_kv_splits * PAGE + sn * SUB_N
        gl.amd.hint.sched_barrier()
        red = _head_sum_fp32(gl.reshape(s_prev, [NW * MW, SUB_N]), wl, NW * BM, SUB_N)
        st_mask = (cb_prev >= -col_r) & (cb_prev < hi)
        gl.amd.cdna4.buffer_store(
            red, ptr=o_base + cb_prev, offsets=o_offs, mask=st_mask
        )
        gl.amd.gfx1250.tdm.async_wait(0)
