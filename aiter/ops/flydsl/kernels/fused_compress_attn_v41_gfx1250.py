# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1 (CSA2) compressor boundary kernel for gfx1250 (wave32).

The V4.1 compressor pools without overlap at ratio 1 or 2, so a boundary's
window is one or two source rows. One launch runs two kinds of task, ``rows``
of them a block, each on ``parts`` waves that split the row's channels:

  * compress task ``i < ccap`` (plan row ``[ragged, batch, position,
    window_len]``): the softmax pool of its ``K = ratio`` sources (the leading
    ``window_len`` from the state ring, the rest from this forward's rows, whose
    gate gets ``ape[k]``), RMSNorm, the pre-RoPE latent echo (bf16, plan-row
    order), the GPT-J RoPE of the last ``rope_head_dim`` channels at
    ``(position // ratio) * ratio`` and the bf16 row into the paged cache at
    compressed row ``position // ratio``;
  * ring task ``ccap <= i < ccap + wcap`` (write-plan row ``[ragged, batch,
    position, -]``): this forward's raw row into ring slot
    ``position % state_size``: kv as fp32, the gate plus ``ape[position %
    ratio]``.

A negative position marks an unused (sentinel) row, which writes nothing.
Compress tasks read the ring as of the previous forward, so a caller putting
both kinds in one launch vouches that no ring slot written is one a boundary
reads (``ring_in_launch`` in ATOM's ``compress_batch``).

Wave ``p`` of a task's ``parts`` owns, in chunk ``c``, channels
``128 (c parts + p) + 4 lane .. + 3``: each load and store instruction covers
one contiguous 512 B (fp32) or 256 B (bf16) span. The RMS sum is a wave
butterfly, then, across parts, a partial a wave through LDS. Since that needs a
block barrier, a block of several tasks holding any compress task runs the
compress path on every wave, a dead one (sentinel row, or a ring task) on row 0
of request 0 and storing nothing; a one-task block with a dead row skips it.
Every load that does not depend on the pool is issued ahead of it. Ratio 1 has
a single source, whose softmax weight is exactly 1, so it reads no gate at
all. (The one difference from the Triton kernel: a non-finite gate makes its
``exp(s - s)`` NaN there, while here the value passes through. V4.1 passes the
value as its own gate at ratio 1, so a non-finite value is NaN / inf in both.)
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import Int32, Int64, T

from .fused_compress_attn_common import _fexp_f32
from .kernels_common import LOG2E
from .mega_moe_tp.common import bld, bst, lds_ld, lds_st, rsrc

WAVE = 32
VEC = 4  # channels a lane owns in one 128-channel chunk
SPAN = WAVE * VEC  # channels a chunk


@functools.cache
def build_compress_attn_v41_gfx1250(
    *,
    head_dim: int,
    rope_head_dim: int,
    ratio: int,
    state_size: int,
    in_bf16: bool,
    score_is_kv: bool,
    rms_weight_bf16: bool,
    cos_bf16: bool,
    has_block_table: bool,
    latent: bool,
    rows: int,
    parts: int,
):
    """One launcher per configuration; all of these are constexpr."""
    D, RD, R, SS = head_dim, rope_head_dim, ratio, state_size
    NOPE = D - RD
    K = R  # no overlap: the pool window is the ratio
    if D % (SPAN * parts) or not 0 < RD <= D or RD % VEC or NOPE % VEC:
        raise ValueError(
            f"unsupported head_dim={D} / rope_head_dim={RD} / parts={parts}"
        )
    if R < 1 or SS < K:
        raise ValueError(f"ratio={R} needs a ring of at least {K}, got {SS}")
    if in_bf16 and K > 1:
        # The ring is fp32: a K > 1 window mixes ring and input rows, and the
        # kernel picks the source by address, which needs one element type.
        raise ValueError("bf16 projections are supported at ratio 1 only")
    CHUNKS = D // (SPAN * parts)
    IN_BYTES = 2 if in_bf16 else 4
    COS_BYTES = 2 if cos_bf16 else 4
    THREADS = WAVE * parts * rows

    name = (
        f"compress_attn_v41_D{D}_RD{RD}_R{R}_SS{SS}"
        f"_{'ibf16' if in_bf16 else 'if32'}{'_skv' if score_is_kv else ''}"
        f"_{'wbf16' if rms_weight_bf16 else 'wf32'}_{'cbf16' if cos_bf16 else 'cf32'}"
        f"{'_bt' if has_block_table else ''}{'_lat' if latent else ''}"
        f"_r{rows}p{parts}_gfx1250"
    )

    def load(rs, off, bf16):
        """VEC channels at element offset ``off`` (lane-relative), as fp32."""
        if const_expr(bf16):
            raw = fx.Vector(bld(rs, off * 2, 0, T.vec(2, T.i32)))
            return raw.bitcast(fx.BFloat16).to(fx.Float32)
        return fx.Vector(bld(rs, off * 4, 0, T.vec(4, T.f32)))

    def store_f32(rs, off, vals):
        bst(fx.Vector.from_elements(vals, fx.Float32), rs, off * 4, 0)

    def store_bf16(rs, off, vals):
        v = fx.Vector.from_elements(vals, fx.Float32).to(fx.BFloat16)
        bst(v.bitcast(fx.Int32), rs, off * 2, 0)

    def load_pair(rs, pair):
        """cos or sin of rotation pairs ``pair``, ``pair + 1`` (pair even)."""
        if const_expr(cos_bf16):
            raw = fx.Int32(bld(rs, pair * fx.Int32(2), 0, T.i32))
            return (
                fx.Vector.from_elements([raw], fx.Int32)
                .bitcast(fx.BFloat16)
                .to(fx.Float32)
            )
        return fx.Vector(bld(rs, pair * fx.Int32(4), 0, T.vec(2, T.f32)))

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(
        kv_in: Int64,
        kv_in_stride: Int32,  # elements
        score_in: Int64,
        score_in_stride: Int32,
        plan: Int64,  # [ccap, 4] i32
        ccap: Int32,
        wplan: Int64,  # [wcap, 4] i32
        wcap: Int32,
        slots: Int64,  # [bs] i32
        kv_state: Int64,  # f32
        kv_slot_stride: Int32,  # elements
        kv_pos_stride: Int32,
        score_state: Int64,
        score_slot_stride: Int32,
        score_pos_stride: Int32,
        ape: Int64,  # [ratio, D] f32
        rms_weight: Int64,
        cos_cache: Int64,  # [max_pos, RD / 2]
        sin_cache: Int64,
        cos_stride: Int32,  # elements
        latent_out: Int64,  # [ccap, D] bf16
        latent_stride: Int32,
        kv_cache: Int64,  # bf16 [pages, k_per_block, D]
        cache_block_stride: Int32,  # elements
        cache_token_stride: Int32,
        block_table: Int64,  # [bs, max_blocks] i32
        bt_stride: Int32,
        k_per_block: Int32,
        eps: fx.Float32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        lane = tid % fx.Int32(WAVE)
        wave = tid // fx.Int32(WAVE)
        row_in_block = wave // fx.Int32(parts)
        part = wave % fx.Int32(parts)
        first = fx.Int32(gpu.block_id("x")) * fx.Int32(rows)
        task = first + row_in_block
        # this lane's channel in chunk c is col[c] + 0 .. VEC - 1
        col = [
            fx.Int32(c * parts * SPAN) + part * fx.Int32(SPAN) + lane * fx.Int32(VEC)
            for c in range(CHUNKS)
        ]
        if const_expr(parts > 1):  # a wave's partial sum of squares
            lds = fx.Int32(
                fx.ptrtoint(
                    fx.SharedAllocator(static=False).allocate(rows * parts * 4)._ptr
                )
            )
        zero = fx.Float32(0.0)
        c_log2e = fx.Float32(LOG2E)

        if first < ccap:  # block-uniform: the barrier below sees every wave
            q = fx.min(task, ccap - fx.Int32(1))
            pv = fx.Vector(bld(rsrc(plan), q * fx.Int32(16), 0, T.vec(4, T.i32)))
            live = (task < ccap) & (pv[2] >= fx.Int32(0))
            # A dead task computes on row 0, request 0, position 0 (all in
            # bounds whatever a sentinel row holds) and stores nothing.
            ragged = live.select(fx.max(pv[0], fx.Int32(0)), fx.Int32(0))
            batch = live.select(fx.max(pv[1], fx.Int32(0)), fx.Int32(0))
            position = live.select(pv[2], fx.Int32(0))
            window_len = live.select(pv[3], fx.Int32(0))

            # With one task a block, a dead one leaves at once; with more, every
            # wave runs to the barrier.
            go = first < ccap
            if const_expr(rows == 1):
                go = live
            if go:
                # ---- loads that do not wait on the pool ----
                w_rs = rsrc(rms_weight)
                wv = [load(w_rs, col[c], rms_weight_bf16) for c in range(CHUNKS)]
                ci = position // fx.Int32(R)
                if const_expr(has_block_table):
                    phys = fx.Int32(
                        bld(
                            rsrc(block_table),
                            (batch * bt_stride + ci // k_per_block) * fx.Int32(4),
                            0,
                            T.i32,
                        )
                    )
                    comp_pos = fx.Int64(ci * fx.Int32(R))
                    cos_rs = rsrc(
                        cos_cache + comp_pos * fx.Int64(cos_stride) * COS_BYTES
                    )
                    sin_rs = rsrc(
                        sin_cache + comp_pos * fx.Int64(cos_stride) * COS_BYTES
                    )
                    rope = []
                    for c in range_constexpr(CHUNKS):
                        if const_expr((c + 1) * parts * SPAN > NOPE):
                            is_rope = col[c] >= fx.Int32(NOPE)
                            pair = fx.max(
                                col[c] - fx.Int32(NOPE), fx.Int32(0)
                            ) // fx.Int32(2)
                            rope.append(
                                (
                                    is_rope,
                                    load_pair(cos_rs, pair),
                                    load_pair(sin_rs, pair),
                                )
                            )
                        else:
                            rope.append(None)

                # ---- the pool ----
                comp = []
                if const_expr(K == 1):
                    # One source, weight exp(0) / exp(0) = 1: the value itself.
                    in_rs = rsrc(
                        kv_in + fx.Int64(ragged) * fx.Int64(kv_in_stride) * IN_BYTES
                    )
                    for c in range_constexpr(CHUNKS):
                        v = load(in_rs, col[c], in_bf16)
                        comp.extend(v[e] for e in range(VEC))
                else:
                    slot = fx.Int64(
                        fx.Int32(bld(rsrc(slots), batch * fx.Int32(4), 0, T.i32))
                    )
                    ape_rs = rsrc(ape)
                    apes = [
                        [
                            load(ape_rs, col[c] + fx.Int32(k * D), False)
                            for c in range(CHUNKS)
                        ]
                        for k in range(K)
                    ]
                    neg_inf = fx.Float32(float("-inf"))
                    # The branches only issue loads; every source's arithmetic waits
                    # until all of them are in flight.

                    def from_input(k):
                        row = fx.Int64(
                            fx.max(ragged - fx.Int32(K - 1 - k), fx.Int32(0))
                        )
                        kvr = rsrc(kv_in + row * fx.Int64(kv_in_stride) * 4)
                        scr = rsrc(score_in + row * fx.Int64(score_in_stride) * 4)
                        return [load(kvr, col[c], False) for c in range(CHUNKS)], [
                            load(scr, col[c], False) for c in range(CHUNKS)
                        ]

                    def from_ring(k):
                        ring = fx.Int64(
                            fx.max(position - fx.Int32(K - 1 - k), fx.Int32(0))
                            % fx.Int32(SS)
                        )
                        kvr = rsrc(
                            kv_state
                            + (
                                slot * fx.Int64(kv_slot_stride)
                                + ring * fx.Int64(kv_pos_stride)
                            )
                            * 4
                        )
                        scr = rsrc(
                            score_state
                            + (
                                slot * fx.Int64(score_slot_stride)
                                + ring * fx.Int64(score_pos_stride)
                            )
                            * 4
                        )
                        return [load(kvr, col[c], False) for c in range(CHUNKS)], [
                            load(scr, col[c], False) for c in range(CHUNKS)
                        ]

                    # the boundary itself is always input: window_len <= K - 1
                    raw = [None] * K
                    raw[K - 1] = from_input(K - 1)
                    for k in range_constexpr(K - 1):
                        # A wave-uniform branch: an input source never waits on the
                        # slot lookup, and no source is loaded twice.
                        kv_v = [
                            fx.Vector.filled(VEC, 0.0, fx.Float32)
                            for _ in range(CHUNKS)
                        ]
                        sc_v = [
                            fx.Vector.filled(VEC, 0.0, fx.Float32)
                            for _ in range(CHUNKS)
                        ]
                        if fx.Int32(k) < window_len:
                            kv_v, sc_v = from_ring(k)
                        else:
                            kv_v, sc_v = from_input(k)
                        raw[k] = (kv_v, sc_v)
                    kvs, scs = [], []
                    for k in range_constexpr(K):
                        kv_v, sc_v = raw[k]
                        kv_k, sc_k = [], []
                        for c in range_constexpr(CHUNKS):
                            for e in range_constexpr(VEC):
                                kv = kv_v[c][e]
                                sc = sc_v[c][e] + apes[k][c][e]
                                if const_expr(k < K - 1):
                                    from_state = fx.Int32(k) < window_len
                                    # before the request (unreachable at ratio 2:
                                    # position 0 is no boundary there)
                                    pad = position < fx.Int32(K - 1 - k)
                                    sc = from_state.select(
                                        sc_v[c][e], sc
                                    )  # the ring's gate holds its ape
                                    # a masked ring row may hold anything, not even a finite value
                                    kv = pad.select(zero, kv)
                                    sc = pad.select(neg_inf, sc)
                                kv_k.append(kv)
                                sc_k.append(sc)
                        kvs.append(kv_k)
                        scs.append(sc_k)
                    for i in range_constexpr(CHUNKS * VEC):
                        # a padded source has score -inf, weight 0; the boundary's is finite
                        m = scs[K - 1][i]
                        for k in range_constexpr(K - 1):
                            m = fx.max(m, scs[k][i])
                        num = zero
                        den = zero
                        for k in range_constexpr(K):
                            w = fx.Float32(_fexp_f32(scs[k][i] - m, c_log2e))
                            num = num + w * kvs[k][i]
                            den = den + w
                        comp.append(num / den)

                # ---- RMSNorm: lane squares, the wave's, then the task's parts ----
                ss = zero
                for i in range_constexpr(CHUNKS * VEC):
                    ss = ss + comp[i] * comp[i]
                for off in (16, 8, 4, 2, 1):
                    ss = ss + ss.shuffle_xor(off, WAVE)
                if const_expr(parts > 1):
                    if lane == fx.Int32(0):
                        lds_st(lds, wave * fx.Int32(4), ss)
                    gpu.barrier()
                    base = row_in_block * fx.Int32(parts * 4)
                    ss = fx.Float32(lds_ld(lds, base, T.f32))
                    for p in range_constexpr(1, parts):
                        ss = ss + fx.Float32(lds_ld(lds, base + fx.Int32(4 * p), T.f32))
                rrms = fmath.rsqrt(ss * fx.Float32(1.0 / D) + eps)
                normed = [
                    comp[c * VEC + e] * rrms * wv[c][e]
                    for c in range(CHUNKS)
                    for e in range(VEC)
                ]

                if live:
                    if const_expr(latent):
                        lat_rs = rsrc(
                            latent_out + fx.Int64(task) * fx.Int64(latent_stride) * 2
                        )
                        for c in range_constexpr(CHUNKS):
                            store_bf16(lat_rs, col[c], normed[c * VEC : (c + 1) * VEC])
                    if const_expr(has_block_table):
                        row_rs = rsrc(
                            kv_cache
                            + (
                                fx.Int64(phys) * fx.Int64(cache_block_stride)
                                + fx.Int64(ci % k_per_block)
                                * fx.Int64(cache_token_stride)
                            )
                            * 2
                        )
                        for c in range_constexpr(CHUNKS):
                            vals = normed[c * VEC : (c + 1) * VEC]
                            if const_expr(rope[c] is not None):
                                # a lane's VEC channels are all NoPE or all RoPE
                                is_rope, cs, sn = rope[c]
                                rot = []
                                for p in range_constexpr(VEC // 2):
                                    ev, od = vals[2 * p], vals[2 * p + 1]
                                    rot.append(
                                        is_rope.select(ev * cs[p] - od * sn[p], ev)
                                    )
                                    rot.append(
                                        is_rope.select(od * cs[p] + ev * sn[p], od)
                                    )
                                vals = rot
                            store_bf16(row_rs, col[c], vals)

        wt = task - ccap
        if (wt >= fx.Int32(0)) & (wt < wcap):
            wpv = fx.Vector(bld(rsrc(wplan), wt * fx.Int32(16), 0, T.vec(4, T.i32)))
            w_ragged, w_batch, w_position = wpv[0], wpv[1], wpv[2]
            if w_position >= fx.Int32(0):
                w_slot = fx.Int64(
                    fx.Int32(bld(rsrc(slots), w_batch * fx.Int32(4), 0, T.i32))
                )
                dst = fx.Int64(w_position % fx.Int32(SS))
                in_rs = rsrc(
                    kv_in + fx.Int64(w_ragged) * fx.Int64(kv_in_stride) * IN_BYTES
                )
                sc_rs = rsrc(
                    score_in + fx.Int64(w_ragged) * fx.Int64(score_in_stride) * IN_BYTES
                )
                ape_rs = rsrc(ape + fx.Int64(w_position % fx.Int32(R)) * (D * 4))
                kvs_rs = rsrc(
                    kv_state
                    + (
                        w_slot * fx.Int64(kv_slot_stride)
                        + dst * fx.Int64(kv_pos_stride)
                    )
                    * 4
                )
                scs_rs = rsrc(
                    score_state
                    + (
                        w_slot * fx.Int64(score_slot_stride)
                        + dst * fx.Int64(score_pos_stride)
                    )
                    * 4
                )
                for c in range_constexpr(CHUNKS):
                    kv_v = load(in_rs, col[c], in_bf16)
                    sc_v = (
                        kv_v
                        if const_expr(score_is_kv)
                        else load(sc_rs, col[c], in_bf16)
                    )
                    ap_v = load(ape_rs, col[c], False)
                    store_f32(kvs_rs, col[c], [kv_v[e] for e in range(VEC)])
                    store_f32(scs_rs, col[c], [sc_v[e] + ap_v[e] for e in range(VEC)])

    @flyc.jit
    def launch(
        kv_in: Int64,
        kv_in_stride: Int32,
        score_in: Int64,
        score_in_stride: Int32,
        plan: Int64,
        ccap: Int32,
        wplan: Int64,
        wcap: Int32,
        slots: Int64,
        kv_state: Int64,
        kv_slot_stride: Int32,
        kv_pos_stride: Int32,
        score_state: Int64,
        score_slot_stride: Int32,
        score_pos_stride: Int32,
        ape: Int64,
        rms_weight: Int64,
        cos_cache: Int64,
        sin_cache: Int64,
        cos_stride: Int32,
        latent_out: Int64,
        latent_stride: Int32,
        kv_cache: Int64,
        cache_block_stride: Int32,
        cache_token_stride: Int32,
        block_table: Int64,
        bt_stride: Int32,
        k_per_block: Int32,
        eps: fx.Float32,
        blocks: Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(
            kv_in,
            kv_in_stride,
            score_in,
            score_in_stride,
            plan,
            ccap,
            wplan,
            wcap,
            slots,
            kv_state,
            kv_slot_stride,
            kv_pos_stride,
            score_state,
            score_slot_stride,
            score_pos_stride,
            ape,
            rms_weight,
            cos_cache,
            sin_cache,
            cos_stride,
            latent_out,
            latent_stride,
            kv_cache,
            cache_block_stride,
            cache_token_stride,
            block_table,
            bt_stride,
            k_per_block,
            eps,
        ).launch(grid=(fx.Int64(blocks), 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch
