# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""All-reduce + residual add + RMSNorm + MXFP4 quant over 2, 4 or 8 gfx950 GPUs.

Rank d owns the columns d S to d S + S - 1 of every row (S = HIDDEN / WORLD). CTA (r, d)
handles slice d of row r: a bf16 reduce-scatter to rank d, then an all-gather of the sum
and of its sum of squares. The inboxes are Lamport slots (0xFFFF is empty) and tagged
words, with one half for each launch parity.
"""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.core import PropagateNan as _PropagateNan

from aiter.ops.triton._gluon_kernels.common.comms_gfx950 import (
    BFLY_ADD,
    bf_hi,
    bf_lo,
    bfly_op,
    canon,
    dword_idx,
    fail_record,
    ld4,
    pack_bf16,
    peer,
    poll_slots,
    poll_tags,
    quad_xor,
    row_sum,
    st4,
    tagged,
    tids,
)
from aiter.ops.triton._gluon_kernels.common.utils import mx_e8m0_ceil
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

_NAN_ALL: gl.constexpr = gl.constexpr(_PropagateNan.ALL)
_SITE_RS: gl.constexpr = gl.constexpr(1)
_SITE_AG: gl.constexpr = gl.constexpr(2)
_SITE_SQ: gl.constexpr = gl.constexpr(3)


_all_reduce_rmsnorm_mxfp4_repr = make_kernel_repr(
    "_all_reduce_rmsnorm_mxfp4_kernel",
    ["HIDDEN", "WORLD", "GEMMA", "SHUFFLE", "num_warps"],
)


@gluon.jit
def _fp4_byte(a, b, scale):
    """One byte of 2 e2m1 (a in the low nibble) of a / scale and b / scale."""
    w = gl.inline_asm_elementwise(
        "v_cvt_scalef32_pk_fp4_f32 $0, $1, $2, $3",
        "=v,v,v,v",
        [a, b, scale],
        gl.int32,
        True,
        1,
    )
    return w & 0xFF


@gluon.jit(
    repr=_all_reduce_rmsnorm_mxfp4_repr,
    do_not_specialize=["rows", "rank", "wait_us"],
)
def _all_reduce_rmsnorm_mxfp4_kernel(
    inp,
    res,
    norm_w,
    xq,
    xs,
    res_out,
    colors,
    peers,
    rows,
    rank,
    wait_us,
    eps,
    HIDDEN: gl.constexpr,
    WORLD: gl.constexpr,
    GEMMA: gl.constexpr,
    SHUFFLE: gl.constexpr,
    GMAX: gl.constexpr,
    RS0: gl.constexpr,
    AG0: gl.constexpr,
    SQ0: gl.constexpr,
):
    """inp, res, res_out: [rows, HIDDEN] bf16 as int32. xq: [rows, HIDDEN / 2] e2m1x2 as
    int32. xs: e8m0 bytes, [rows, HIDDEN / 32] or the shuffled layout (SHUFFLE). peers:
    the buffers of ranks rank, rank + 1, .... RS0, AG0, SQ0: the byte offsets of the
    inboxes. GMAX: the most rows of a launch."""
    W: gl.constexpr = gl.num_warps()
    S: gl.constexpr = HIDDEN // WORLD  # columns of a slice
    NVS: gl.constexpr = S // 8  # 16-byte vectors of a slice
    SDW: gl.constexpr = S // 2  # dwords of a slice
    NP: gl.constexpr = WORLD - 1
    RSW: gl.constexpr = RS0 // 4
    AGW: gl.constexpr = AG0 // 4
    SQX: gl.constexpr = SQ0 // 8
    NWA: gl.constexpr = (NVS + 63) // 64
    SCN: gl.constexpr = (HIDDEN // 32 + 7) // 8 * 8  # padded scale columns
    gl.static_assert(S % 32 == 0, "a slice must hold whole groups of 32")
    gl.static_assert(NVS <= 64 * W, "too few warps for a slice")
    gl.static_assert(len(peers) == WORLD, "one buffer for each rank")
    bufs = ()
    for d in gl.static_range(WORLD):
        bufs = bufs + (gl.multiple_of(peers[d].to(gl.pointer_type(gl.int32)), 16),)
    own = bufs[0]
    own64 = gl.multiple_of(peers[0].to(gl.pointer_type(gl.int64)), 16)
    bid = gl.program_id(0)
    r = bid // WORLD
    # Rotate the slice with the row: the owner CTAs of a rank spread over the XCDs.
    dabs = (bid % WORLD + r) % WORLD
    tid = tids(W)
    lane = tid % 64
    wave = tid // 64
    act = tid < NVS
    zi = gl.zeros_like(tid)
    k4 = dword_idx(W)
    colour = gl.load(colors + bid)
    par = colour & 1
    tag = colour + 1
    ticks = wait_us.to(gl.int64) * 100  # s_memrealtime is 100 MHz
    is_owner = dabs == rank
    row_dw = r * (HIDDEN // 2)
    col_dw = dabs * SDW + tid * 4

    # Loads of the slice before the pushes and the waits.
    x_w = ld4(inp, row_dw + col_dw, act, W)
    res_w = ld4(res, row_dw + col_dw, act, W)
    w_w = ld4(norm_w, col_dw, act, W)

    # The bf16 sum h: rank d adds the ranks and pushes h, the other ranks wait for it.
    if is_owner:
        o_addrs = ()
        for o_d in gl.static_range(1, WORLD):
            o_base = RSW + ((par * WORLD + (rank + o_d) % WORLD) * GMAX + r) * SDW
            o_addrs = o_addrs + (own + o_base + tid * 4,)
        o_failed, o_got = poll_slots(own, o_addrs, act, ticks, NP)
        fail_record(bufs, rank, colour, _SITE_RS, (lane == 0) & (o_failed == 1))
        hw = row_sum((x_w,), o_got, rank, WORLD, 1, tid)
        o_ag = AGW + ((par * WORLD + rank) * GMAX + r) * SDW
        cw = (canon(hw[0]), canon(hw[1]), canon(hw[2]), canon(hw[3]))
        for o_d in gl.static_range(1, WORLD):
            st4(bufs[o_d], o_ag + tid * 4, cw, act, W)
    else:
        p_slot = RSW + ((par * WORLD + rank) * GMAX + r) * SDW
        cx = (canon(x_w[0]), canon(x_w[1]), canon(x_w[2]), canon(x_w[3]))
        st4(
            peer(bufs, (dabs - rank + WORLD) % WORLD, WORLD),
            p_slot + tid * 4,
            cx,
            act,
            W,
        )
        r_ag = AGW + ((par * WORLD + dabs) * GMAX + r) * SDW
        r_failed, r_got = poll_slots(own, (own + r_ag + tid * 4,), act, ticks, 1)
        fail_record(bufs, rank, colour, _SITE_AG, (lane == 0) & (r_failed == 1))
        hw = (r_got[0][0], r_got[0][1], r_got[0][2], r_got[0][3])

    # Residual add and the sum of squares of the slice.
    s = ()
    for e in gl.static_range(4):
        s = s + (
            bf_lo(hw[e]) + bf_lo(res_w[e]),
            bf_hi(hw[e]) + bf_hi(res_w[e]),
        )
    sq = s[0] * s[0]
    for k in gl.static_range(1, 8):
        sq = sq + s[k] * s[k]
    sq = bfly_op(gl.where(act, sq, 0.0), BFLY_ADD)
    red = gl.allocate_shared_memory(
        gl.float32, [64], gl.SwizzledSharedLayout(1, 1, 1, [0])
    )
    red.scatter(sq, gl.where(lane == 0, wave, 63), 0)
    gl.barrier()
    part = red.gather(zi, 0)
    for wv in gl.static_range(1, NWA):
        part = part + red.gather(zi + wv, 0)

    # The sums of squares of the slices, added in rank order.
    sqb = SQX + (par * GMAX + r) * WORLD
    if is_owner:
        pw = tagged(tag, part.to(gl.int32, bitcast=True))
        for q in gl.static_range(WORLD):
            b64 = gl.multiple_of(peers[q].to(gl.pointer_type(gl.int64)), 16)
            gl.amd.cdna4.buffer_store(pw, b64, sqb + rank + zi, mask=tid == 0)
    q_addrs = ()
    for q in gl.static_range(WORLD):
        q_addrs = q_addrs + (own64 + sqb + q + zi,)
    q_failed, q_vals = poll_tags(own, q_addrs, act, tag, ticks, WORLD, True)
    fail_record(bufs, rank, colour, _SITE_SQ, (lane == 0) & (q_failed == 1))
    tot = q_vals[0].to(gl.float32, bitcast=True)
    for q in gl.static_range(1, WORLD):
        tot = tot + q_vals[q].to(gl.float32, bitcast=True)
    var = gl.div_rn(tot, gl.full(tot.shape, HIDDEN, gl.float32, tot.type.layout))
    one = gl.full(tot.shape, 1.0, gl.float32, tot.type.layout)
    rstd = gl.div_rn(one, gl.sqrt_rn(var + eps))

    # RMSNorm and MXFP4 quant of the slice, as per_1x32_f4_quant_hip.
    yv = ()
    for e in gl.static_range(4):
        wl = bf_lo(w_w[e])
        wh = bf_hi(w_w[e])
        if GEMMA:
            wl = 1.0 + wl
            wh = 1.0 + wh
        yw = pack_bf16((s[2 * e] * rstd) * wl, (s[2 * e + 1] * rstd) * wh)
        yv = yv + (bf_lo(yw), bf_hi(yw))
    am = gl.abs(yv[0])
    for e in gl.static_range(1, 8):
        am = gl.maximum(am, gl.abs(yv[e]), propagate_nan=_NAN_ALL)
    am = gl.maximum(am, quad_xor(am, 1), propagate_nan=_NAN_ALL)
    am = gl.maximum(am, quad_xor(am, 2), propagate_nan=_NAN_ALL)
    ex = mx_e8m0_ceil(am * (1.0 / 6.0))
    scale = (ex << 23).to(gl.float32, bitcast=True)
    word = _fp4_byte(yv[0], yv[1], scale)
    for k in gl.static_range(1, 4):
        word = word | (_fp4_byte(yv[2 * k], yv[2 * k + 1], scale) << (8 * k))
    vec = dabs * NVS + tid
    gl.store(xq + r * (HIDDEN // 8) + vec, word, mask=act)
    g = vec // 4
    if SHUFFLE:
        # mx_scale_shuffle_idx of csrc/include/mx_quant_utils.h
        sidx = (
            (r // 32) * SCN * 32
            + (g // 8) * 256
            + (g % 4) * 64
            + (r % 16) * 4
            + ((g % 8) // 4) * 2
            + (r % 32) // 16
        )
    else:
        sidx = r * (HIDDEN // 32) + g
    gl.store(xs + sidx, ex.to(gl.uint8), mask=act & (lane % 4 == 0))
    rw = ()
    for e in gl.static_range(4):
        rw = rw + (pack_bf16(s[2 * e], s[2 * e + 1]),)
    st4(res_out, row_dw + col_dw, rw, act, W)

    # Write the empty mark back into the slots of this CTA, then advance the colour.
    sent = gl.full(
        [64 * W, 4], -1, gl.int32, gl.BlockedLayout([1, 4], [64, 1], [W, 1], [1, 0])
    )
    if is_owner:
        for q_d in gl.static_range(1, WORLD):
            q_base = RSW + ((par * WORLD + (rank + q_d) % WORLD) * GMAX + r) * SDW
            gl.amd.cdna4.buffer_store(
                sent,
                own,
                (q_base + tid * 4)[:, None] + k4,
                mask=act[:, None] & (k4 < 4),
            )
    else:
        q_ag = AGW + ((par * WORLD + dabs) * GMAX + r) * SDW
        gl.amd.cdna4.buffer_store(
            sent, own, (q_ag + tid * 4)[:, None] + k4, mask=act[:, None] & (k4 < 4)
        )
    gl.barrier()
    gl.store(
        colors + bid + gl.zeros_like(tid),
        colour + 1 + gl.zeros_like(tid),
        mask=tid == 0,
    )
