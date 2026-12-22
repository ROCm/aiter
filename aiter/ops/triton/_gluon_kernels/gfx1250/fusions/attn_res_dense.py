# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Dense BF16 AttnRes with register-resident rows or pipelined TDM loads."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton._gluon_kernels.gfx1250.fusions.attn_res import _issue_plain
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr


@gluon.jit
def _coefficients(
    dp,
    sp,
    dbank,
    sbank,
    rows,
    eps,
    DEPTH: gl.constexpr,
    NBP: gl.constexpr,
    H: gl.constexpr,
    LAYOUT: gl.constexpr,
):
    if DEPTH == 1:
        # Match the producer's joint reduction, including its rounding order.
        sums = gl.sum(gl.join(gl.join(dbank, sbank), gl.join(dp, sp)), axis=1)
        pair_b, pair_p = gl.split(sums)
        d_b, q_b = gl.split(pair_b)
        d_p, q_p = gl.split(pair_p)
        row_layout: gl.constexpr = gl.SliceLayout(1, LAYOUT)
        d_b = gl.convert_layout(d_b, row_layout)[:, None]
        q_b = gl.convert_layout(q_b, row_layout)[:, None]
        d_p = gl.amd.slice(gl.convert_layout(d_p, row_layout)[:, None], [1, 1], [0, 0])
        q_p = gl.amd.slice(gl.convert_layout(q_p, row_layout)[:, None], [1, 1], [0, 0])
        lp = d_p * gl.rsqrt(q_p * (1.0 / H) + eps)
        lb = d_b * gl.rsqrt(q_b * (1.0 / H) + eps)
    else:
        lp = gl.sum(dp, axis=1, keep_dims=True) * gl.rsqrt(
            gl.sum(sp, axis=1, keep_dims=True) * (1.0 / H) + eps
        )
        lb = gl.sum(dbank, axis=1, keep_dims=True) * gl.rsqrt(
            gl.sum(sbank, axis=1, keep_dims=True) * (1.0 / H) + eps
        )
    if NBP > DEPTH:
        lb = gl.where(rows < DEPTH, lb, float("-inf"))
    m = gl.maximum(gl.max(lb, axis=0, keep_dims=True), lp)
    ep = gl.exp(lp - m)
    eb = gl.exp(lb - m)
    inv = 1.0 / (gl.sum(eb, axis=0, keep_dims=True) + ep)
    return ep * inv, eb * inv


@gluon.jit
def _mix(p, bank, ep, eb, DEPTH: gl.constexpr, C: gl.constexpr):
    value = p.to(gl.float32) * ep
    for r in gl.static_range(DEPTH):
        value = gl.fma(
            gl.amd.slice(bank, [1, C], [r, 0]),
            gl.amd.slice(eb, [1, 1], [r, 0]),
            value,
        )
    return value


@gluon.jit(repr=make_kernel_repr("_attn_res_direct", ["DEPTH", "WAVES"]))
def _attn_res_direct(
    prefix,
    delta,
    blocks,
    norm,
    proj,
    out_norm,
    output,
    T,
    eps,
    out_eps,
    DEPTH: gl.constexpr,
    NBP: gl.constexpr,
    WAVES: gl.constexpr,
):
    # One workgroup owns a complete row. Keep the live rows in registers
    # across the softmax and load the output norm only in the second pass.
    H: gl.constexpr = 7168
    C: gl.constexpr = 1024
    layout: gl.constexpr = gl.BlockedLayout(
        [NBP, 32 // WAVES], [1, 32], [1, WAVES], [1, 0]
    )
    tok = gl.program_id(0)
    cols = gl.arange(0, C, layout=gl.SliceLayout(0, layout))[None, :]
    rows = gl.arange(0, NBP, layout=gl.SliceLayout(1, layout))[:, None]
    w = ()
    for j in gl.static_range(7):
        cc = j * C + cols
        w += (gl.load(norm + cc).to(gl.float32) * gl.load(proj + cc).to(gl.float32),)

    dp = gl.zeros([1, C], gl.float32, layout)
    sp = gl.zeros([1, C], gl.float32, layout)
    dbank = gl.zeros([NBP, C], gl.float32, layout)
    sbank = gl.zeros([NBP, C], gl.float32, layout)
    p = ()
    bank = ()
    for j in gl.static_range(7):
        ix = tok * H + j * C + cols
        x = gl.load(prefix + ix)
        y = gl.load(delta + ix)
        z = (x.to(gl.float32) + y.to(gl.float32)).to(gl.bfloat16)
        p += (z,)
        pc = z.to(gl.float32)
        ptr = blocks + tok * 8 * H + rows * H + j * C + cols
        tile = gl.load(ptr, mask=rows < DEPTH, other=0)
        bank += (tile,)
        v = tile.to(gl.float32)
        dp = gl.fma(pc, w[j], dp)
        sp = gl.fma(pc, pc, sp)
        dbank = gl.fma(v, w[j], dbank)
        sbank = gl.fma(v, v, sbank)

    ep, eb = _coefficients(dp, sp, dbank, sbank, rows, eps, DEPTH, NBP, H, layout)
    mixed = ()
    ow = ()
    sq = gl.zeros([1, C], gl.float32, layout)
    for j in gl.static_range(7):
        gl.store(prefix + tok * H + j * C + cols, p[j])
        ow += (gl.load(out_norm + j * C + cols).to(gl.float32),)
        value = _mix(p[j], bank[j].to(gl.float32), ep, eb, DEPTH, C)
        mixed += (value,)
        sq = gl.fma(value, value, sq)
    rs = gl.rsqrt(gl.sum(sq, axis=1, keep_dims=True) * (1.0 / H) + out_eps)
    for j in gl.static_range(7):
        result = (mixed[j] * rs * ow[j]).to(gl.bfloat16)
        gl.store(output + tok * H + j * C + cols, result)


@gluon.jit(repr=make_kernel_repr("_attn_res_pipeline", ["DEPTH", "WAVES"]))
def _attn_res_pipeline(
    prefix,
    delta,
    blocks,
    norm,
    proj,
    out_norm,
    output,
    T,
    eps,
    out_eps,
    DEPTH: gl.constexpr,
    NBP: gl.constexpr,
    PS: gl.constexpr,
    PW: gl.constexpr,
    WAVES: gl.constexpr,
):
    H: gl.constexpr = 7168
    C: gl.constexpr = 1024
    BD: gl.constexpr = 8192
    layout: gl.constexpr = gl.BlockedLayout(
        [NBP, 32 // WAVES], [1, 32], [1, WAVES], [1, 0]
    )
    smem: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
    pid = gl.program_id(0)
    grid = gl.num_programs(0)
    count = gl.cdiv(T - pid, grid)
    # With a small live bank, keep BF16 tiles across the softmax in
    # registers. This frees the sole LDS slot for the next row after pass A.
    KEEP: gl.constexpr = DEPTH == 1
    SLOTS: gl.constexpr = 1 if KEEP else 2
    pb = gl.allocate_shared_memory(gl.bfloat16, [SLOTS, 1, BD], smem)
    db = gl.allocate_shared_memory(gl.bfloat16, [SLOTS, 1, BD], smem)
    bb = ()
    for i in gl.static_range(len(PW)):
        bb += (gl.allocate_shared_memory(gl.bfloat16, [SLOTS, NBP, PW[i]], smem),)

    _issue_plain(
        prefix,
        delta,
        blocks,
        T,
        H,
        H,
        8 * H,
        pb,
        db,
        bb,
        pid,
        0,
        H,
        DEPTH,
        True,
        NBP,
        BD,
        PS,
        PW,
        smem,
    )
    cols = gl.arange(0, C, layout=gl.SliceLayout(0, layout))[None, :]
    rows = gl.arange(0, NBP, layout=gl.SliceLayout(1, layout))[:, None]
    w = ()
    ow = ()
    for j in gl.static_range(7):
        cc = j * C + cols
        w += (gl.load(norm + cc).to(gl.float32) * gl.load(proj + cc).to(gl.float32),)
        ow += (gl.load(out_norm + cc).to(gl.float32),)

    if not KEEP:
        # Publish tile zero to the whole workgroup before prefetching tile one.
        gl.amd.gfx1250.tdm.async_wait(0)
        gl.barrier()
        if count > 1:
            _issue_plain(
                prefix,
                delta,
                blocks,
                T,
                H,
                H,
                8 * H,
                pb,
                db,
                bb,
                pid + grid,
                1,
                H,
                DEPTH,
                True,
                NBP,
                BD,
                PS,
                PW,
                smem,
            )

    for k in range(count):
        tok = pid + k * grid
        if KEEP:
            gl.amd.gfx1250.tdm.async_wait(0)
            gl.barrier()
        slot = k % SLOTS
        bank = ()
        p = ()
        dp = gl.zeros([1, C], gl.float32, layout)
        sp = gl.zeros([1, C], gl.float32, layout)
        dbank = gl.zeros([NBP, C], gl.float32, layout)
        sbank = gl.zeros([NBP, C], gl.float32, layout)
        for i in gl.static_range(len(PW)):
            for j in gl.static_range(min(PW[i], H - PS[i]) // C):
                x = pb.index(slot).slice(PS[i] + j * C, C, 1).load(layout)
                y = db.index(slot).slice(PS[i] + j * C, C, 1).load(layout)
                z = (x.to(gl.float32) + y.to(gl.float32)).to(gl.bfloat16)
                p += (z,)
                pc = z.to(gl.float32)
                tile = bb[i].index(slot).slice(j * C, C, 1).load(layout)
                if KEEP:
                    bank += (tile,)
                v = tile.to(gl.float32)
                dp = gl.fma(pc, w[PS[i] // C + j], dp)
                sp = gl.fma(pc, pc, sp)
                dbank = gl.fma(v, w[PS[i] // C + j], dbank)
                sbank = gl.fma(v, v, sbank)

        if KEEP and k + 1 < count:
            gl.barrier()
            _issue_plain(
                prefix,
                delta,
                blocks,
                T,
                H,
                H,
                8 * H,
                pb,
                db,
                bb,
                tok + grid,
                0,
                H,
                DEPTH,
                True,
                NBP,
                BD,
                PS,
                PW,
                smem,
            )
        ep, eb = _coefficients(dp, sp, dbank, sbank, rows, eps, DEPTH, NBP, H, layout)
        if DEPTH == 1:
            for j in gl.static_range(7):
                gl.store(prefix + tok * H + j * C + cols, p[j])
        mixed = ()
        sq = gl.zeros([1, C], gl.float32, layout)
        for i in gl.static_range(len(PW)):
            for j in gl.static_range(min(PW[i], H - PS[i]) // C):
                if KEEP:
                    v = bank[PS[i] // C + j].to(gl.float32)
                else:
                    v = bb[i].index(slot).slice(j * C, C, 1).load(layout).to(gl.float32)
                value = _mix(p[PS[i] // C + j], v, ep, eb, DEPTH, C)
                sq = gl.fma(value, value, sq)
                mixed += (value,)

        # All waves finish using k before its slot is refilled for k+2.
        # The other slot holds k+1. No outstanding load survives the last row.
        if not KEEP and k + 1 < count:
            gl.amd.gfx1250.tdm.async_wait(0)
            gl.barrier()
            if k + 2 < count:
                _issue_plain(
                    prefix,
                    delta,
                    blocks,
                    T,
                    H,
                    H,
                    8 * H,
                    pb,
                    db,
                    bb,
                    tok + 2 * grid,
                    slot,
                    H,
                    DEPTH,
                    True,
                    NBP,
                    BD,
                    PS,
                    PW,
                    smem,
                )
        # Move global writes past the handoff to overlap with TDM.
        if DEPTH != 1:
            for j in gl.static_range(7):
                gl.store(prefix + tok * H + j * C + cols, p[j])
        rs = gl.rsqrt(gl.sum(sq, axis=1, keep_dims=True) * (1.0 / H) + out_eps)
        for j in gl.static_range(7):
            result = (mixed[j] * rs * ow[j]).to(gl.bfloat16)
            gl.store(output + tok * H + j * C + cols, result)
