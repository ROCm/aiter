# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx1250 Gluon kernels of ``attn_res_gate``.

The math is the packed + prefix ``SEPARATE`` path of ``attnres_fwd_kernel``.
The block_residual rows go from HBM to LDS with TENSOR_LOAD_TO_LDS, two
rows before the row that the loop reduces. This hides the row load latency
without more VGPRs.

``attn_res_gate_tdm_kernel_gfx1250`` reduces a row as one [BD] tile. When D is
a multiple of the layout width CW = 256 * NUM_WARPS, two kernels share one
chunked per-token arithmetic instead (``_score``, ``_step``, ``_finish``):

* ``attn_res_gate_chunk_kernel_gfx1250`` (and its ``_rt`` copy with B as a
  runtime value): one program per token, all of its loads in flight at once.
  Small token counts.
* ``attn_res_gate_stream_kernel_gfx1250``: a persistent grid; every row of a
  token goes through one TDM ring that runs across token boundaries. Large
  token counts.

They run the same FP32 operations in the same order for a token, so its
result does not depend on which of them ran, on the token count, or on the
other tokens of the batch.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr


@gluon.jit
def _sum_products_fma(x, y, BD: gl.constexpr):
    # Fuse the (0, 2) and (1, 3) pairs without automatic FP fusion.
    # Both split axes are register-local with this kernel's sizePerThread=8.
    gl.static_assert(BD >= 4 and BD % 4 == 0)
    x0, x1 = gl.split(gl.permute(x.reshape([BD // 4, 2, 2]), (0, 2, 1)))
    y0, y1 = gl.split(gl.permute(y.reshape([BD // 4, 2, 2]), (0, 2, 1)))
    partial = gl.fma(x0, y0, x1 * y1)
    return gl.sum(partial.reshape([BD // 2]), axis=0)


_attn_res_gate_tdm_kernel_gfx1250_repr = make_kernel_repr(
    "attn_res_gate_tdm_kernel_gfx1250",
    [
        "D",
        "BD",
        "NUM_WARPS",
        "HAS_ONORM",
        "DO_ADD",
        "DO_ADD2",
        "WRITE_PREF",
        "QUANT_FP8",
    ],
)


@gluon.jit(repr=_attn_res_gate_tdm_kernel_gfx1250_repr)
def attn_res_gate_tdm_kernel_gfx1250(
    res_packed,
    prefix,
    w,
    ow,
    o,
    o_scale,
    add_hidden,
    add_hidden2,
    prefix_out,
    B,
    stride_res_n,
    stride_res_l,
    eps,
    out_eps,
    scale,
    FP8_MAX,
    D: gl.constexpr,
    BD: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    HAS_ONORM: gl.constexpr,
    DO_ADD: gl.constexpr,
    DO_ADD2: gl.constexpr,
    WRITE_PREF: gl.constexpr,
    QUANT_FP8: gl.constexpr,
):
    """One program per token. ``prefix``, ``add_hidden``, ``add_hidden2``,
    ``prefix_out`` and ``o`` are contiguous ``[N, D]``. Requires B >= 1."""
    PREFETCH: gl.constexpr = 2
    layout: gl.constexpr = gl.BlockedLayout([8], [32], [NUM_WARPS], [0])
    t = gl.program_id(0).to(gl.int64)
    o_d = gl.arange(0, BD, layout=layout)
    m_d = o_d < D
    b_qw = gl.amd.cdna5.buffer_load(w, o_d, mask=m_d, other=0.0).to(gl.float32)
    # Issue the prefix loads before the TDM transfers, so that all loads of the
    # token are in flight together.
    ps_raw = gl.amd.cdna5.buffer_load(prefix + t * D, o_d, mask=m_d, other=0.0)
    if DO_ADD:
        hs_raw = gl.amd.cdna5.buffer_load(add_hidden + t * D, o_d, mask=m_d, other=0.0)
    if DO_ADD2:
        hs2_raw = gl.amd.cdna5.buffer_load(
            add_hidden2 + t * D, o_d, mask=m_d, other=0.0
        )

    # One [1, BD] LDS tile for each row. TDM writes zeros in columns D..BD.
    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=res_packed + t * stride_res_n,
        shape=(B, D),
        strides=(stride_res_l, 1),
        block_shape=(1, BD),
        layout=shared,
    )
    rows = gl.allocate_shared_memory(
        res_packed.dtype.element_ty, [PREFETCH + 1, 1, BD], shared
    )
    # The first rows load while the prefix work runs.
    for j in gl.static_range(PREFETCH):
        gl.amd.cdna5.tdm.async_load(desc, [j, 0], rows.index(j), pred=j < B)

    ps = ps_raw.to(gl.float32)
    if DO_ADD:
        ps += hs_raw.to(gl.float32)
    if DO_ADD2:
        ps += hs2_raw.to(gl.float32)
    if WRITE_PREF:
        gl.amd.cdna5.buffer_store(
            ps.to(prefix_out.dtype.element_ty), prefix_out + t * D, o_d, mask=m_d
        )
    # The prefix is the first softmax term.
    rstd = gl.rsqrt(gl.fma(_sum_products_fma(ps, ps, BD), 1.0 / D, eps))
    b_m = _sum_products_fma(ps, b_qw, BD) * rstd * scale
    b_acc = gl.full([], 1.0, dtype=gl.float32)
    b_o = ps
    for i_l in range(B):
        # Wait until row i_l is in LDS. Each wave waits for its own slice.
        if i_l + 1 < B:
            gl.amd.cdna5.tdm.async_wait(1)
        else:
            gl.amd.cdna5.tdm.async_wait(0)
        # TritonAMDGPUMembar::runOnOperation (TritonAMDGPUToLLVM/Membar.cpp, Triton 3.9)
        # inserts the workgroup barrier that orders all waves' LDS accesses before refill.
        gl.amd.cdna5.tdm.async_load(
            desc,
            [i_l + PREFETCH, 0],
            rows.index((i_l + PREFETCH) % (PREFETCH + 1)),
            pred=i_l + PREFETCH < B,
        )
        # Expose TDM's zero padding to the compiler.
        v = gl.where(
            m_d,
            rows.index(i_l % (PREFETCH + 1)).reshape([BD]).load(layout).to(gl.float32),
            0.0,
        )
        rstd = gl.rsqrt(gl.fma(_sum_products_fma(v, v, BD), 1.0 / D, eps))
        s = _sum_products_fma(v, b_qw, BD) * rstd * scale
        b_mp = b_m
        b_m = gl.maximum(b_m, s)
        r = gl.exp(b_mp - b_m)
        p = gl.exp(s - b_m)
        b_acc = gl.fma(b_acc, r, p)
        b_o = gl.fma(b_o, r, p * v)

    b_o = b_o * (1.0 / b_acc)
    if HAS_ONORM:
        b_o_rstd = gl.rsqrt(
            gl.fma(
                _sum_products_fma(gl.where(m_d, b_o, 0.0), gl.where(m_d, b_o, 0.0), BD),
                1.0 / D,
                out_eps,
            )
        )
        b_ow = gl.amd.cdna5.buffer_load(ow, o_d, mask=m_d, other=0.0).to(gl.float32)
        b_o = b_o * b_o_rstd * b_ow
    if QUANT_FP8:
        # Same scale as the Triton kernel, which is bit-exact with the HIP
        # per-token quant. An all-zero row gets scale 0.
        b_amax = gl.max(gl.abs(gl.where(m_d, b_o, 0.0)), axis=0)
        b_oscale = b_amax * (1.0 / FP8_MAX)
        gl.store(o_scale + t, b_oscale.to(o_scale.dtype.element_ty))
        b_o = b_o * gl.where(b_oscale > 0.0, 1.0 / b_oscale, 0.0)
    gl.amd.cdna5.buffer_store(b_o.to(o.dtype.element_ty), o + t * D, o_d, mask=m_d)


# Chunked row math of the chunk and stream kernels. A row is a tuple of
# NCH = D // CW tensors of [CW]: no work on the padding columns of a [BD]
# tile, and FMA chains over the chunks before one cross-lane reduction.


@gluon.jit
def _chunks_global(ptr, offs, NCH: gl.constexpr, CW: gl.constexpr):
    x = (gl.amd.cdna5.buffer_load(ptr, offs),)
    for c in gl.static_range(1, NCH):
        x = x + (gl.amd.cdna5.buffer_load(ptr, offs + c * CW),)
    return x


@gluon.jit
def _chunks_lds(
    row, layout: gl.constexpr, NCH: gl.constexpr, CW: gl.constexpr, BD: gl.constexpr
):
    v = row.reshape([BD])
    x = (v.slice(0, CW).load(layout).to(gl.float32),)
    for c in gl.static_range(1, NCH):
        x = x + (v.slice(c * CW, CW).load(layout).to(gl.float32),)
    return x


@gluon.jit
def _chunks_f32(x, NCH: gl.constexpr):
    y = (x[0].to(gl.float32),)
    for c in gl.static_range(1, NCH):
        y = y + (x[c].to(gl.float32),)
    return y


@gluon.jit
def _chunks_add(x, y, NCH: gl.constexpr):
    z = (x[0] + y[0],)
    for c in gl.static_range(1, NCH):
        z = z + (x[c] + y[c],)
    return z


@gluon.jit
def _score(x, qw, D: gl.constexpr, eps, scale, NCH: gl.constexpr):
    """rstd(x) * (x . qw) * scale; both sums go through one cross-wave exchange."""
    sq = x[0] * x[0]
    dt = x[0] * qw[0]
    for c in gl.static_range(1, NCH):
        sq = gl.fma(x[c], x[c], sq)
        dt = gl.fma(x[c], qw[c], dt)
    sq, dt = gl.split(gl.sum(gl.join(sq, dt), axis=0))
    return dt * gl.rsqrt(gl.fma(sq, 1.0 / D, eps)) * scale


@gluon.jit
def _step(b_m, b_acc, b_o, v, qw, D: gl.constexpr, eps, scale, NCH: gl.constexpr):
    """Fold block row ``v`` into the online softmax."""
    s = _score(v, qw, D, eps, scale, NCH)
    return _fold(b_m, b_acc, b_o, v, s, NCH)


@gluon.jit
def _fold(b_m, b_acc, b_o, v, s, NCH: gl.constexpr):
    """Fold block row ``v`` with its score ``s`` into the online softmax."""
    b_mp = b_m
    b_m = gl.maximum(b_m, s)
    r = gl.exp(b_mp - b_m)
    p = gl.exp(s - b_m)
    b_acc = gl.fma(b_acc, r, p)
    if b_mp == b_m:
        # r is exactly 1: skip the rescale
        z = (gl.fma(v[0], p, b_o[0]),)
        for c in gl.static_range(1, NCH):
            z = z + (gl.fma(v[c], p, b_o[c]),)
    else:
        z = (gl.fma(v[0], p, b_o[0] * r),)
        for c in gl.static_range(1, NCH):
            z = z + (gl.fma(v[c], p, b_o[c] * r),)
    return b_m, b_acc, z


@gluon.jit
def _finish(
    b_o,
    b_acc,
    b_ow,
    t,
    o,
    o_scale,
    offs,
    D: gl.constexpr,
    out_eps,
    FP8_MAX,
    HAS_ONORM: gl.constexpr,
    QUANT_FP8: gl.constexpr,
    NCH: gl.constexpr,
    CW: gl.constexpr,
):
    """Normalize the mix, apply the output RMSNorm (``b_ow``: FP32 chunks) and
    the per-token FP8 quant, store ``o``."""
    inv_acc = 1.0 / b_acc
    z = (b_o[0] * inv_acc,)
    for c in gl.static_range(1, NCH):
        z = z + (b_o[c] * inv_acc,)
    b_o = z
    if HAS_ONORM:
        sq = b_o[0] * b_o[0]
        for c in gl.static_range(1, NCH):
            sq = gl.fma(b_o[c], b_o[c], sq)
        rstd = gl.rsqrt(gl.fma(gl.sum(sq, axis=0), 1.0 / D, out_eps))
        z = (b_o[0] * rstd * b_ow[0],)
        for c in gl.static_range(1, NCH):
            z = z + (b_o[c] * rstd * b_ow[c],)
        b_o = z
    if QUANT_FP8:
        # Same scale as attn_res_gate_tdm_kernel_gfx1250.
        amax = gl.abs(b_o[0])
        for c in gl.static_range(1, NCH):
            amax = gl.maximum(amax, gl.abs(b_o[c]))
        b_oscale = gl.max(amax, axis=0) * (1.0 / FP8_MAX)
        gl.store(o_scale + t, b_oscale.to(o_scale.dtype.element_ty))
        inv = gl.where(b_oscale > 0.0, 1.0 / b_oscale, 0.0)
        z = (b_o[0] * inv,)
        for c in gl.static_range(1, NCH):
            z = z + (b_o[c] * inv,)
        b_o = z
    for c in gl.static_range(NCH):
        gl.amd.cdna5.buffer_store(
            b_o[c].to(o.dtype.element_ty), o + t * D, offs + c * CW
        )


_CHUNK_KEYS = [
    "D",
    "NUM_WARPS",
    "PREFETCH",
    "HAS_ONORM",
    "DO_ADD",
    "DO_ADD2",
    "WRITE_PREF",
    "QUANT_FP8",
]


def _attn_res_gate_chunk_kernel_gfx1250(
    res_packed,
    prefix,
    w,
    ow,
    o,
    o_scale,
    add_hidden,
    add_hidden2,
    prefix_out,
    B,
    stride_res_n,
    stride_res_l,
    eps,
    out_eps,
    scale,
    FP8_MAX,
    D: gl.constexpr,
    BD: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    PREFETCH: gl.constexpr,
    HAS_ONORM: gl.constexpr,
    DO_ADD: gl.constexpr,
    DO_ADD2: gl.constexpr,
    WRITE_PREF: gl.constexpr,
    QUANT_FP8: gl.constexpr,
):
    """One program per token, as attn_res_gate_tdm_kernel_gfx1250 (same
    arguments), with the chunked row math and PREFETCH rows in flight."""
    CW: gl.constexpr = 256 * NUM_WARPS
    NCH: gl.constexpr = D // CW
    gl.static_assert(NCH * CW == D)
    gl.static_assert(D <= BD)
    layout: gl.constexpr = gl.BlockedLayout([8], [32], [NUM_WARPS], [0])
    t = gl.program_id(0).to(gl.int64)
    offs = gl.arange(0, CW, layout=layout)
    b_qw = _chunks_f32(_chunks_global(w, offs, NCH, CW), NCH)
    ps_raw = _chunks_global(prefix + t * D, offs, NCH, CW)
    if DO_ADD:
        hs_raw = _chunks_global(add_hidden + t * D, offs, NCH, CW)
    if DO_ADD2:
        hs2_raw = _chunks_global(add_hidden2 + t * D, offs, NCH, CW)

    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=res_packed + t * stride_res_n,
        shape=(B, D),
        strides=(stride_res_l, 1),
        block_shape=(1, BD),
        layout=shared,
    )
    rows = gl.allocate_shared_memory(
        res_packed.dtype.element_ty, [PREFETCH + 1, 1, BD], shared
    )
    for j in gl.static_range(PREFETCH):
        gl.amd.cdna5.tdm.async_load(desc, [j, 0], rows.index(j), pred=j < B)

    ps = _chunks_f32(ps_raw, NCH)
    if DO_ADD:
        ps = _chunks_add(ps, _chunks_f32(hs_raw, NCH), NCH)
    if DO_ADD2:
        ps = _chunks_add(ps, _chunks_f32(hs2_raw, NCH), NCH)
    if WRITE_PREF:
        for c in gl.static_range(NCH):
            gl.amd.cdna5.buffer_store(
                ps[c].to(prefix_out.dtype.element_ty), prefix_out + t * D, offs + c * CW
            )
    # The prefix is the first softmax term.
    b_m = _score(ps, b_qw, D, eps, scale, NCH)
    b_acc = gl.full([], 1.0, dtype=gl.float32)
    b_o = ps
    for i_l in range(B):
        # Every step issues one transfer, predicated off past B. Those still
        # count in TENSORcnt and retire in order, so row i_l is in LDS once
        # PREFETCH - 1 transfers are outstanding. AMD's membar pass puts an
        # s_barrier after the wait, ahead of the refill of row i_l - 1's slot.
        gl.amd.cdna5.tdm.async_wait(PREFETCH - 1)
        gl.amd.cdna5.tdm.async_load(
            desc,
            [i_l + PREFETCH, 0],
            rows.index((i_l + PREFETCH) % (PREFETCH + 1)),
            pred=i_l + PREFETCH < B,
        )
        v = _chunks_lds(rows.index(i_l % (PREFETCH + 1)), layout, NCH, CW, BD)
        b_m, b_acc, b_o = _step(b_m, b_acc, b_o, v, b_qw, D, eps, scale, NCH)
    if HAS_ONORM:
        # one row for all tokens (an L2 hit), so it needs no early load
        b_ow = _chunks_f32(_chunks_global(ow, offs, NCH, CW), NCH)
    else:
        b_ow = b_o
    _finish(
        b_o,
        b_acc,
        b_ow,
        t,
        o,
        o_scale,
        offs,
        D,
        out_eps,
        FP8_MAX,
        HAS_ONORM,
        QUANT_FP8,
        NCH,
        CW,
    )


# B == 1 specialized for up to two programs a CU (decode: a shorter critical path);
# with more programs a CU, B as a runtime value (fewer VGPRs, more programs).
attn_res_gate_chunk_kernel_gfx1250 = gluon.jit(
    repr=make_kernel_repr("attn_res_gate_chunk_kernel_gfx1250", _CHUNK_KEYS)
)(_attn_res_gate_chunk_kernel_gfx1250)
attn_res_gate_chunk_rt_kernel_gfx1250 = gluon.jit(
    repr=make_kernel_repr("attn_res_gate_chunk_rt_kernel_gfx1250", _CHUNK_KEYS),
    do_not_specialize=["B"],
)(_attn_res_gate_chunk_kernel_gfx1250)


_BATCH_KEYS = [
    "D",
    "NUM_WARPS",
    "NB",
    "HAS_ONORM",
    "DO_ADD",
    "DO_ADD2",
    "WRITE_PREF",
    "QUANT_FP8",
]


@gluon.jit(repr=make_kernel_repr("attn_res_gate_batch_kernel_gfx1250", _BATCH_KEYS))
def attn_res_gate_batch_kernel_gfx1250(
    res_packed,
    prefix,
    w,
    ow,
    o,
    o_scale,
    add_hidden,
    add_hidden2,
    prefix_out,
    B,
    stride_res_n,
    stride_res_l,
    eps,
    out_eps,
    scale,
    FP8_MAX,
    D: gl.constexpr,
    BD: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    NB: gl.constexpr,
    HAS_ONORM: gl.constexpr,
    DO_ADD: gl.constexpr,
    DO_ADD2: gl.constexpr,
    WRITE_PREF: gl.constexpr,
    QUANT_FP8: gl.constexpr,
):
    """The chunk kernel (same arguments, ``NB == B`` block rows instead of
    PREFETCH) for a bank that fits LDS whole: every row's transfer is issued at
    once, every score is reduced before the online softmax folds the rows in, in
    row order, and the output-norm weight loads with the prefix. The rows' scores
    no longer wait on each other's fold, and nothing refills a slot. The per-token
    FP32 operations, and their order, are the chunk kernel's."""
    CW: gl.constexpr = 256 * NUM_WARPS
    NCH: gl.constexpr = D // CW
    gl.static_assert(NCH * CW == D)
    gl.static_assert(D <= BD)
    gl.static_assert(NB >= 1)
    layout: gl.constexpr = gl.BlockedLayout([8], [32], [NUM_WARPS], [0])
    t = gl.program_id(0).to(gl.int64)
    offs = gl.arange(0, CW, layout=layout)
    b_qw = _chunks_f32(_chunks_global(w, offs, NCH, CW), NCH)
    ps_raw = _chunks_global(prefix + t * D, offs, NCH, CW)
    if DO_ADD:
        hs_raw = _chunks_global(add_hidden + t * D, offs, NCH, CW)
    if DO_ADD2:
        hs2_raw = _chunks_global(add_hidden2 + t * D, offs, NCH, CW)
    if HAS_ONORM:
        # one row for all tokens; loaded now, it is in registers by the finish
        ow_raw = _chunks_global(ow, offs, NCH, CW)

    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=res_packed + t * stride_res_n,
        shape=(NB, D),
        strides=(stride_res_l, 1),
        block_shape=(1, BD),
        layout=shared,
    )
    rows = gl.allocate_shared_memory(res_packed.dtype.element_ty, [NB, 1, BD], shared)
    for j in gl.static_range(NB):
        gl.amd.cdna5.tdm.async_load(desc, [j, 0], rows.index(j))

    ps = _chunks_f32(ps_raw, NCH)
    if DO_ADD:
        ps = _chunks_add(ps, _chunks_f32(hs_raw, NCH), NCH)
    if DO_ADD2:
        ps = _chunks_add(ps, _chunks_f32(hs2_raw, NCH), NCH)
    if WRITE_PREF:
        for c in gl.static_range(NCH):
            gl.amd.cdna5.buffer_store(
                ps[c].to(prefix_out.dtype.element_ty), prefix_out + t * D, offs + c * CW
            )
    # The prefix is the first softmax term.
    b_m = _score(ps, b_qw, D, eps, scale, NCH)
    # Transfers retire in order: row j has landed once NB - 1 - j are outstanding.
    scores = ()
    for j in gl.static_range(NB):
        gl.amd.cdna5.tdm.async_wait(NB - 1 - j)
        v = _chunks_lds(rows.index(j), layout, NCH, CW, BD)
        scores = scores + (_score(v, b_qw, D, eps, scale, NCH),)
    b_acc = gl.full([], 1.0, dtype=gl.float32)
    b_o = ps
    for j in gl.static_range(NB):
        v = _chunks_lds(rows.index(j), layout, NCH, CW, BD)
        b_m, b_acc, b_o = _fold(b_m, b_acc, b_o, v, scores[j], NCH)
    if HAS_ONORM:
        b_ow = _chunks_f32(ow_raw, NCH)
    else:
        b_ow = b_o
    _finish(
        b_o,
        b_acc,
        b_ow,
        t,
        o,
        o_scale,
        offs,
        D,
        out_eps,
        FP8_MAX,
        HAS_ONORM,
        QUANT_FP8,
        NCH,
        CW,
    )


@gluon.jit
def _issue_tile(q, dst, walk, descs, NP: gl.constexpr, DO_ADD2: gl.constexpr):
    """Issue the program's q-th ring row. Its tokens are tfirst, tfirst + GP,
    ... (< tend), N rows each: prefix, addends, B block rows, output-norm
    weight. Past the last token the transfer is predicated off (it still
    counts in TENSORcnt and retires in order)."""
    tfirst, GP, tend, N, B = walk
    ps_desc, hs_desc, hs2_desc, br_desc, ow_desc = descs
    kk = q // N
    jj = q - kk * N
    tok = tfirst + kk * GP
    pred = tok < tend
    if jj < NP:
        if jj == 0:
            gl.amd.cdna5.tdm.async_load(ps_desc, [tok, 0, 0], dst, pred=pred)
        elif DO_ADD2:
            if jj == 1:
                gl.amd.cdna5.tdm.async_load(hs_desc, [tok, 0, 0], dst, pred=pred)
            else:
                gl.amd.cdna5.tdm.async_load(hs2_desc, [tok, 0, 0], dst, pred=pred)
        else:
            gl.amd.cdna5.tdm.async_load(hs_desc, [tok, 0, 0], dst, pred=pred)
    elif jj < NP + B:
        gl.amd.cdna5.tdm.async_load(br_desc, [tok, jj - NP, 0], dst, pred=pred)
    else:
        gl.amd.cdna5.tdm.async_load(ow_desc, [0, 0, 0], dst, pred=pred)


@gluon.jit
def _ring_step(
    q,
    rows,
    walk,
    descs,
    layout: gl.constexpr,
    NP: gl.constexpr,
    DO_ADD2: gl.constexpr,
    SLOTS: gl.constexpr,
    NCH: gl.constexpr,
    CW: gl.constexpr,
    BD: gl.constexpr,
):
    """Ring row q as FP32 chunks. Row q has landed once SLOTS - 2 younger
    transfers are outstanding; the membar s_barrier after the wait makes every
    wave's slice visible. The reads of row q - 1 all precede that barrier, so
    its slot then takes row q + SLOTS - 1."""
    gl.amd.cdna5.tdm.async_wait(SLOTS - 2)
    x = _chunks_lds(rows.index(q % SLOTS), layout, NCH, CW, BD)
    nxt = q + SLOTS - 1
    _issue_tile(nxt, rows.index(nxt % SLOTS), walk, descs, NP, DO_ADD2)
    return x


_attn_res_gate_stream_kernel_gfx1250_repr = make_kernel_repr(
    "attn_res_gate_stream_kernel_gfx1250",
    [
        "D",
        "NUM_WARPS",
        "SLOTS",
        "OW_TDM",
        "HAS_ONORM",
        "DO_ADD",
        "DO_ADD2",
        "WRITE_PREF",
        "QUANT_FP8",
    ],
)


@gluon.jit(repr=_attn_res_gate_stream_kernel_gfx1250_repr, do_not_specialize=["N", "B"])
def attn_res_gate_stream_kernel_gfx1250(
    res_packed,
    prefix,
    w,
    ow,
    o,
    o_scale,
    add_hidden,
    add_hidden2,
    prefix_out,
    N,
    B,
    stride_res_n,
    stride_res_l,
    eps,
    out_eps,
    scale,
    FP8_MAX,
    D: gl.constexpr,
    BD: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    SLOTS: gl.constexpr,
    OW_TDM: gl.constexpr,
    HAS_ONORM: gl.constexpr,
    DO_ADD: gl.constexpr,
    DO_ADD2: gl.constexpr,
    WRITE_PREF: gl.constexpr,
    QUANT_FP8: gl.constexpr,
):
    """Persistent: a program walks its tokens' rows through one ring of SLOTS
    LDS rows with SLOTS - 1 transfers in flight, across token boundaries, so
    the next token's rows land while this one is reduced and stored. Program p
    takes tokens p, p + G, ... (G programs). The prefix and addends, and the
    output-norm weight when OW_TDM, must share res_packed's dtype."""
    CW: gl.constexpr = 256 * NUM_WARPS
    NCH: gl.constexpr = D // CW
    gl.static_assert(NCH * CW == D)
    gl.static_assert(D <= BD)
    NP: gl.constexpr = 3 if DO_ADD2 else (2 if DO_ADD else 1)
    NW: gl.constexpr = 1 if OW_TDM else 0
    layout: gl.constexpr = gl.BlockedLayout([8], [32], [NUM_WARPS], [0])
    pid = gl.program_id(0)
    G = gl.num_programs(0)
    rows_per_token = B + (NP + NW)
    K = gl.maximum(N - pid + G - 1, 0) // G

    offs = gl.arange(0, CW, layout=layout)
    b_qw = _chunks_f32(_chunks_global(w, offs, NCH, CW), NCH)

    shared: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    ps_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=prefix,
        shape=(N, 1, D),
        strides=(D, D, 1),
        block_shape=(1, 1, BD),
        layout=shared,
    )
    hs_desc = ps_desc
    hs2_desc = ps_desc
    ow_desc = ps_desc
    if DO_ADD:
        hs_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
            base=add_hidden,
            shape=(N, 1, D),
            strides=(D, D, 1),
            block_shape=(1, 1, BD),
            layout=shared,
        )
    if DO_ADD2:
        hs2_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
            base=add_hidden2,
            shape=(N, 1, D),
            strides=(D, D, 1),
            block_shape=(1, 1, BD),
            layout=shared,
        )
    if OW_TDM:
        ow_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
            base=ow,
            shape=(1, 1, D),
            strides=(D, D, 1),
            block_shape=(1, 1, BD),
            layout=shared,
        )
    br_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=res_packed,
        shape=(N, B, D),
        strides=(stride_res_n, stride_res_l, 1),
        block_shape=(1, 1, BD),
        layout=shared,
    )
    rows = gl.allocate_shared_memory(
        res_packed.dtype.element_ty, [SLOTS, 1, 1, BD], shared
    )
    walk = (pid, G, N, rows_per_token, B)
    descs = (ps_desc, hs_desc, hs2_desc, br_desc, ow_desc)
    for q0 in gl.static_range(SLOTS - 1):
        _issue_tile(q0, rows.index(q0), walk, descs, NP, DO_ADD2)
    for k in range(K):
        t = (pid + k * G).to(gl.int64)
        q = k * rows_per_token
        for j in gl.static_range(NP):
            x = _ring_step(
                q + j, rows, walk, descs, layout, NP, DO_ADD2, SLOTS, NCH, CW, BD
            )
            if j == 0:
                ps = x
            else:
                ps = _chunks_add(ps, x, NCH)
        if WRITE_PREF:
            for c in gl.static_range(NCH):
                gl.amd.cdna5.buffer_store(
                    ps[c].to(prefix_out.dtype.element_ty),
                    prefix_out + t * D,
                    offs + c * CW,
                )
        b_m = _score(ps, b_qw, D, eps, scale, NCH)
        b_acc = gl.full([], 1.0, dtype=gl.float32)
        b_o = ps
        for i_l in range(B):
            v = _ring_step(
                q + NP + i_l, rows, walk, descs, layout, NP, DO_ADD2, SLOTS, NCH, CW, BD
            )
            b_m, b_acc, b_o = _step(b_m, b_acc, b_o, v, b_qw, D, eps, scale, NCH)
        if OW_TDM:
            b_ow = _ring_step(
                q + NP + B, rows, walk, descs, layout, NP, DO_ADD2, SLOTS, NCH, CW, BD
            )
        elif HAS_ONORM:
            b_ow = _chunks_f32(_chunks_global(ow, offs, NCH, CW), NCH)
        else:
            b_ow = b_o
        _finish(
            b_o,
            b_acc,
            b_ow,
            t,
            o,
            o_scale,
            offs,
            D,
            out_eps,
            FP8_MAX,
            HAS_ONORM,
            QUANT_FP8,
            NCH,
            CW,
        )
    gl.amd.cdna5.tdm.async_wait(0)
