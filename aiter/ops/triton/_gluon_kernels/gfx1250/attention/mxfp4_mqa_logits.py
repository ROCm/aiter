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


@gluon.jit
def _welford_pair(mean, m2, OFF: gl.constexpr, COUNT: gl.constexpr):
    """torch's cuWelfordCombine of lanes i and i + OFF of [R, 2 * OFF], COUNT values each."""
    R: gl.constexpr = mean.shape[0]
    own_mean, other_mean = gl.split(gl.permute(gl.reshape(mean, [R, 2, OFF]), [0, 2, 1]))
    own_m2, other_m2 = gl.split(gl.permute(gl.reshape(m2, [R, 2, OFF]), [0, 2, 1]))
    delta = own_mean - other_mean
    mean = 0.5 * other_mean + 0.5 * own_mean
    return mean, (other_m2 + own_m2) + delta * delta * (COUNT * 0.5)


@gluon.jit
def _index_keys(kv_ptr, stride_kv, norm_w_ptr, norm_b_ptr, eps, rows, live, NP: gl.constexpr):
    """vLLM's fused-prologue key of each row: bf16 LayerNorm as torch 2.13 on gfx1250
    (Welford, 32 lanes x 4, tree), then MXFP4. Returns e2m1 bytes [NP, 64] and e8m0 [NP, 4]."""
    # a row a thread: every combine and split stays in registers
    KL: gl.constexpr = gl.BlockedLayout([1, 32, 4], [32, 1, 1], [gl.num_warps(), 1, 1], [2, 1, 0])
    r3 = gl.convert_layout(rows, gl.SliceLayout(1, gl.SliceLayout(2, KL)))[:, None, None]
    l3 = gl.convert_layout(live, gl.SliceLayout(1, gl.SliceLayout(2, KL)))[:, None, None]
    lane = gl.arange(0, 32, layout=gl.SliceLayout(0, gl.SliceLayout(2, KL)))[None, :, None]
    jj = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(1, KL)))[None, None, :]
    d = lane * 4 + jj
    x = gl.load(kv_ptr + r3.to(gl.int64) * stride_kv + d, mask=l3 & (d < 128), other=0.0)
    x = x.to(gl.float32)
    mean = gl.zeros([NP, 32], gl.float32, gl.SliceLayout(2, KL))
    m2 = gl.zeros([NP, 32], gl.float32, gl.SliceLayout(2, KL))
    for j in gl.static_range(4):
        v = gl.sum(gl.where(jj == j, x, 0.0), 2)
        delta = v - mean
        # v_rcp_f32 reciprocals; only 1/3 is inexact
        rcp = 0.3333333134651184 if j == 2 else 1.0 / (j + 1.0)
        mean = gl.fma(delta, rcp, mean)
        m2 = gl.fma(delta, v - mean, m2)
    mean, m2 = _welford_pair(mean, m2, 16, 4)
    mean, m2 = _welford_pair(mean, m2, 8, 8)
    mean, m2 = _welford_pair(mean, m2, 4, 16)
    mean, m2 = _welford_pair(mean, m2, 2, 32)
    mean, m2 = _welford_pair(mean, m2, 1, 64)
    mean = gl.convert_layout(gl.sum(mean, 1), gl.SliceLayout(1, gl.SliceLayout(2, KL)))
    m2 = gl.convert_layout(gl.sum(m2, 1), gl.SliceLayout(1, gl.SliceLayout(2, KL)))
    rstd = gl.rsqrt(m2 / 128.0 + eps)[:, None, None]
    w = gl.load(norm_w_ptr + d).to(gl.bfloat16).to(gl.float32)
    bb = gl.load(norm_b_ptr + d).to(gl.bfloat16).to(gl.float32)
    t = rstd * (x - mean[:, None, None])
    y = gl.fma(w, t, bb)
    bits = y.to(gl.int32, bitcast=True)
    # torch rounds element 2 of each 4 once (v_fma_mixlo_bf16): break ties
    exact = gl.fma(w.to(gl.float64), t.to(gl.float64), bb.to(gl.float64) - y)
    tie = ((bits & 0xFFFF) == 0x8000) & (d % 4 == 2)
    step = gl.where((exact > 0) == (y > 0), 1, -1)
    bits = gl.where(tie & (exact != 0), bits + step, bits)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
    v = gl.reshape(bits.to(gl.float32, bitcast=True), [NP, 4, 32])
    scale = gl.maximum(gl.max(gl.abs(v), 2) / 6.0, 1.0e-4)
    sb = scale.to(gl.int32, bitcast=True)
    expo = gl.minimum(((sb >> 23) & 255) + ((sb & 0x7FFFFF) != 0), 254)
    scale = (expo << 23).to(gl.float32, bitcast=True)
    xq = v / gl.expand_dims(scale, 2)
    a = gl.abs(xq)
    code = (a > 0.25).to(gl.uint8)
    code += (a >= 0.75).to(gl.uint8)
    code += (a > 1.25).to(gl.uint8)
    code += (a >= 1.75).to(gl.uint8)
    code += (a > 2.5).to(gl.uint8)
    code += (a >= 3.5).to(gl.uint8)
    code += (a > 5.0).to(gl.uint8)
    code |= ((xq < 0) & (code != 0)).to(gl.uint8) << 3
    lo, hi = gl.split(gl.reshape(code, [NP, 64, 2]))
    return lo | (hi << 4), expo.to(gl.uint8)



@gluon.jit
def _patch_page(k_buf, s_buf, keys, scs, sel, offs, PAGE: gl.constexpr):
    """Overwrite the LDS copy of a cache page with the rows' new keys at offs where sel."""
    NW: gl.constexpr = gl.num_warps()
    NP: gl.constexpr = keys.shape[0]
    PL: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [NW, 1], [1, 0])
    SL: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [NW, 1], [1, 0])
    page = k_buf.load(PL)
    sc = s_buf.load(SL)
    r = gl.arange(0, PAGE, layout=gl.SliceLayout(1, PL))[:, None]
    rs = gl.arange(0, PAGE, layout=gl.SliceLayout(1, SL))[:, None]
    rn = gl.arange(0, NP, layout=gl.SliceLayout(1, keys.type.layout))
    rns = gl.arange(0, NP, layout=gl.SliceLayout(1, scs.type.layout))
    for n in gl.static_range(NP):
        hit = gl.sum(gl.where((rn == n) & sel, 1, 0), 0) > 0
        off = gl.sum(gl.where(rn == n, offs, 0), 0)
        kn = gl.sum(gl.where(rn[:, None] == n, keys.to(gl.int32), 0), 0)
        sn = gl.sum(gl.where(rns[:, None] == n, scs.to(gl.int32), 0), 0)
        kn = gl.convert_layout(kn.to(gl.uint8), gl.SliceLayout(0, PL))
        sn = gl.convert_layout(sn.to(gl.uint8), gl.SliceLayout(0, SL))
        page = gl.where((r == off) & hit, kn[None, :], page)
        sc = gl.where((rs == off) & hit, sn[None, :], sc)
    k_buf.store(page)
    s_buf.store(sc)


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
    key_ptr=None,  # bf16 [B * NEXT_N, >= 128] raw keys (KEYS), row stride stride_key
    stride_key=0,
    norm_w_ptr=None,  # fp32 [128] LayerNorm weight / bias (KEYS)
    norm_b_ptr=None,
    eps=0.0,
    slot_ptr=None,  # int64 [num_keys] cache slots, negative = no key (KEYS)
    num_keys=0,
    KEYS: gl.constexpr = False,
):
    """Paged MXFP4 decode logits: request b's NEXT_N rows over the s-th share of its pages.

    KEYS also does the vLLM indexer prologue's key insert: the program owning the page of
    row n's position (its row context - 1) LayerNorms + quantizes the key, writes it to the
    cache slot and patches its own LDS copy of the page. No program reads another's write.
    """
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

        if KEYS:
            NP: gl.constexpr = 8 if NEXT_N <= 8 else NEXT_N
            KB: gl.constexpr = gl.BlockedLayout([1, 16], [8, 4], [NW, 1], [1, 0])
            SB: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [NW, 1], [1, 0])
            rn = gl.arange(0, NP, layout=gl.SliceLayout(1, KB))
            row = b * NEXT_N + rn
            valid = (rn < NEXT_N) & (row < num_keys)
            slot = gl.load(slot_ptr + row, mask=valid, other=-1).to(gl.int64)
            if CTX_PER_ROW:
                rc = gl.load(ctx_ptr + row, mask=rn < NEXT_N, other=0)
            else:
                rc = ctx - NEXT_N + rn + 1
            pos = gl.minimum(rc, ctx) - 1
            lp = gl.maximum(pos, 0) // PAGE
            inside = (pos >= 0) & (lp < n_tiles)
            own = valid & (slot >= 0) & inside & (lp % num_kv_splits == pid_s)
            write = own | (valid & (slot >= 0) & (~inside) & (pid_s == 0))
            phys = gl.load(bt_row + lp, mask=own, other=-1).to(gl.int64)
            k_step = (lp - pid_s) // num_kv_splits
            patch = own & (slot // PAGE == phys)
            p_lo = gl.min(gl.where(patch, k_step, 1 << 30), 0)
            p_hi = gl.max(gl.where(patch, k_step, -1), 0)
            k_off = (slot % PAGE).to(gl.int32)
            keys = gl.zeros([NP, D], gl.uint8, KB)
            scs = gl.zeros([NP, 4], gl.uint8, SB)
            if gl.max(write.to(gl.int32), 0) > 0:
                keys, scs = _index_keys(
                    key_ptr, stride_key, norm_w_ptr, norm_b_ptr, eps, row, write, NP
                )
                keys = gl.convert_layout(keys, KB)
                scs = gl.convert_layout(scs, SB)
                base = kv_ptr + (slot // PAGE) * stride_blk + (slot % PAGE) * D
                gl.store(
                    base[:, None] + gl.arange(0, D, layout=gl.SliceLayout(0, KB))[None, :],
                    keys,
                    mask=write[:, None],
                )
                sbase = gl.convert_layout(
                    kv_ptr + (slot // PAGE) * stride_blk + PAGE * D + (slot % PAGE) * 4,
                    gl.SliceLayout(1, SB),
                )
                gl.store(
                    sbase[:, None] + gl.arange(0, 4, layout=gl.SliceLayout(0, SB))[None, :],
                    scs,
                    mask=gl.convert_layout(write, gl.SliceLayout(1, SB))[:, None],
                )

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
        if KEYS:
            if (p_lo == 0) | (p_hi == 0):
                _patch_page(
                    k_smem.index(0), s_smem.index(0), keys, scs, patch & (k_step == 0), k_off, PAGE
                )

        k_bcast = gl.zeros([NW, D, SUB_N], gl.uint8, dot_b)
        ks_bcast = gl.zeros([NW, SUB_N, 4], gl.uint8, sc_b)
        k_cur = k_smem.index(0).slice(0, SUB_N).permute([1, 0]).load(layout=k_l)
        ks_cur = s_smem.index(0).slice(0, SUB_N).load(layout=ks_l)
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
                cb = i * num_kv_splits * PAGE + sn * SUB_N
                if (sn + 1) * SUB_N < PAGE:
                    k_next = k_smem.index(buf).slice((sn + 1) * SUB_N, SUB_N)
                    ks_next = s_smem.index(buf).slice((sn + 1) * SUB_N, SUB_N)
                else:
                    # page i + 1 has landed; refill this slot with page i + NB
                    gl.amd.gfx1250.tdm.async_wait(2 * (NB - 2))
                    if KEYS:
                        if (p_lo == i + 1) | (p_hi == i + 1):
                            _patch_page(
                                k_smem.index((i + 1) % NB),
                                s_smem.index((i + 1) % NB),
                                keys,
                                scs,
                                patch & (k_step == i + 1),
                                k_off,
                                PAGE,
                            )
                    nb = i + NB  # its id: lane nb & 31 of the current chunk
                    if (nb & 31) == 0:
                        id_cur = id_nxt
                        t = gl.minimum(
                            pid_s + (nb + 32 + lane) * num_kv_splits, max_blocks - 1
                        )
                        id_nxt = gl.load(bt_row + t)
                    page = gl.sum(gl.where(lane == (nb & 31), id_cur, 0), axis=0)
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
                    gl.reshape(s_cur, [NW * MW, SUB_N]), wl, NW * BM, SUB_N
                )
                if cb <= cb_full:
                    gl.amd.cdna4.buffer_store(
                        red, ptr=o_base + cb, offsets=o_offs, mask=real
                    )
                else:
                    st_mask = (cb >= -col_r) & (cb < hi)
                    gl.amd.cdna4.buffer_store(
                        red, ptr=o_base + cb, offsets=o_offs, mask=st_mask
                    )
        gl.amd.gfx1250.tdm.async_wait(0)
