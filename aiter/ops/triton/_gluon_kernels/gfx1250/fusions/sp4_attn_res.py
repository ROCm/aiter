# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ordered BF16 reduction and in-place AttnRes for four token shards."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr


@gluon.jit
def _padd(a, b):
    return (a + b).to(gl.bfloat16)


@gluon.jit
def _fold(a, b, c, d):
    return _padd(_padd(_padd(a, b), c), d)


@gluon.jit(repr=make_kernel_repr("_sp4_send", ["BLOCK"]))
def _send_words(X, Dest, rank, local_words, q, BLOCK: gl.constexpr):
    # Three remote peers, each with its own uniform slot after the hidden region.
    layout: gl.constexpr = gl.BlockedLayout([4], [32], [4], [0])
    pid = gl.program_id(0)
    step = pid % 3 + 1
    owner = (rank + step) % 4
    idx = (pid // 3) * BLOCK + gl.arange(0, BLOCK, layout=layout)
    src = owner * local_words + idx
    # Reinterpret packed pairs at compile time, avoiding a host-side tensor view.
    X = X.to(gl.pointer_type(gl.int32))
    val = gl.load(X + src, mask=src < q * 4, other=0)
    ptr = gl.load(Dest + owner).to(gl.pointer_type(gl.int32))
    gl.store(gl.multiple_of(ptr, 16) + (7 - step) * local_words + idx, val)


@gluon.jit(repr=make_kernel_repr("_sp4_sum", ["BLOCK", "RANK"]))
def _sum_packed(Slots, X, Out, n, q, RANK: gl.constexpr, BLOCK: gl.constexpr):
    # TP4, 6912..8192 tokens, 2048 elements per CTA, four waves.
    L: gl.constexpr = gl.BlockedLayout([8], [32], [4], [0])
    pid = gl.program_id(0)
    j = pid * BLOCK + gl.arange(0, BLOCK, layout=L)
    g = RANK * n + j
    if RANK == 3:
        a = gl.load(X + g, mask=g < q * 4, other=0.0)
    else:
        a = gl.load(X + g)
    b = gl.load(Slots + 4 * n + j)
    c = gl.load(Slots + 5 * n + j)
    d = gl.load(Slots + 6 * n + j)
    # Rotate the finished BF16 folds at the unpadded quarter boundary.
    cut = (RANK + 1) * q - RANK * n
    y = _fold(a, b, c, d)
    if pid * BLOCK + BLOCK > cut:
        y = gl.where(j < cut, y, _fold(b, c, d, a))
    gl.store(Out + j, y)


@gluon.jit
def _issue_plain(
    valid,
    shards,
    n,
    senders,
    prefix_ptr,
    delta_ptr,
    blocks_ptr,
    T,
    stride_prefix_m,
    stride_delta_m,
    stride_block_m,
    pbuf,
    dbuf,
    bbuf,
    tok,
    slot,
    HIDDEN: gl.constexpr,
    NUM_BLOCKS: gl.constexpr,
    HAS_DELTA: gl.constexpr,
    NBP: gl.constexpr,
    BD: gl.constexpr,
    PS: gl.constexpr,
    PW: gl.constexpr,
    smem_layout: gl.constexpr,
    LOAD_INPUT: gl.constexpr = True,
    LOAD_BANK: gl.constexpr = True,
):
    if LOAD_INPUT:
        desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
            prefix_ptr, [T, HIDDEN], [stride_prefix_m, 1], [1, BD], smem_layout
        )
        gl.amd.gfx1250.tdm.async_load(desc, [tok, 0], pbuf.index(slot))
        if HAS_DELTA:
            desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                delta_ptr, [valid, HIDDEN], [stride_delta_m, 1], [1, BD], smem_layout
            )
            gl.amd.gfx1250.tdm.async_load(desc, [tok, 0], dbuf.index(slot))
        if shards is not None:
            src = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                shards + 4 * n, [3 * T, HIDDEN], [HIDDEN, 1], [1, BD], smem_layout
            )
            for j in gl.static_range(3):
                gl.amd.gfx1250.tdm.async_load(
                    src, [tok + j * T, 0], senders[j].index(slot)
                )
    if LOAD_BANK:
        for i in gl.static_range(len(PW) * (NUM_BLOCKS > 0)):
            desc = gl.amd.gfx1250.tdm.make_tensor_descriptor(
                blocks_ptr + tok.to(gl.int64) * stride_block_m,
                [NUM_BLOCKS, HIDDEN],
                [HIDDEN, 1],
                [NBP, PW[i]],
                smem_layout,
            )
            gl.amd.gfx1250.tdm.async_load(desc, [0, PS[i]], bbuf[i].index(slot))


@gluon.jit(
    repr=make_kernel_repr(
        "_sp4_attn_res",
        ["NUM_BLOCKS", "HAS_DELTA", "WRITE_BLOCK", "NUM_WARPS", "NSLOT", "DENSE"],
    )
)
def _attn_res_publish_kernel(
    shards,
    cut,
    n,
    VALID,
    prefix_ptr,
    delta_ptr,
    blocks_ptr,
    norm_weight_ptr,
    qk_weight_ptr,
    output_norm_weight_ptr,
    dest_ptrs,
    rank,
    T,
    stride_prefix_m,
    stride_delta_m,
    stride_block_m,
    eps,
    output_norm_eps,
    HIDDEN: gl.constexpr,
    NUM_BLOCKS: gl.constexpr,
    BLOCK_WRITE_IDX: gl.constexpr,
    HAS_DELTA: gl.constexpr,
    WRITE_BLOCK: gl.constexpr,
    STORE_PREFIX: gl.constexpr,
    APPLY_OUTPUT_NORM: gl.constexpr,
    NBP: gl.constexpr,
    EPL: gl.constexpr,
    C: gl.constexpr,
    NCH: gl.constexpr,
    BD: gl.constexpr,
    PS: gl.constexpr,
    PW: gl.constexpr,
    NSLOT: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    EARLY: gl.constexpr,
    UB: gl.constexpr = 0,
    EXPLICIT_READY: gl.constexpr = True,
    DENSE: gl.constexpr = False,
):
    pid = gl.program_id(0)
    grid = gl.num_programs(0)
    n_tok = gl.cdiv(T - pid, grid)

    RECEIVE: gl.constexpr = shards is not None
    # The dense launch plan has checked the row strides, shape and input type.
    if DENSE:
        gl.static_assert(HAS_DELTA and NSLOT == 1 and EARLY == 1)
        stride_prefix_m = HIDDEN
        stride_delta_m = HIDDEN
        stride_block_m = 8 * HIDDEN
    STAGE_BANK: gl.constexpr = RECEIVE and NUM_BLOCKS > 4
    BANK_SLOTS: gl.constexpr = 2 if STAGE_BANK else NSLOT
    if STAGE_BANK:
        gl.static_assert(NUM_WARPS == 8 and NSLOT == 1 and EARLY == 1 and UB == 0)
        gl.static_assert(NUM_BLOCKS <= 8 and HAS_DELTA)
    L: gl.constexpr = 1 + 3 * RECEIVE + HAS_DELTA + (NUM_BLOCKS > 0) * len(PW)
    layout: gl.constexpr = gl.BlockedLayout([NBP, EPL], [1, 32], [1, NUM_WARPS], [1, 0])
    smem_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
    dtype: gl.constexpr = prefix_ptr.dtype.element_ty

    pbuf = gl.allocate_shared_memory(dtype, [NSLOT, 1, BD], smem_layout)
    dbuf = (
        gl.allocate_shared_memory(dtype, [NSLOT, 1, BD], smem_layout)
        if HAS_DELTA
        else pbuf
    )
    senders = ()
    for s in gl.static_range(3 * RECEIVE):
        senders += (gl.allocate_shared_memory(dtype, [NSLOT, 1, BD], smem_layout),)
    bbuf = ()
    for i in gl.static_range(len(PW) * (NUM_BLOCKS > 0)):
        bbuf += (
            gl.allocate_shared_memory(dtype, [BANK_SLOTS, NBP, PW[i]], smem_layout),
        )

    if NSLOT == 2 or DENSE:
        _issue_plain(
            VALID,
            shards,
            n,
            senders,
            prefix_ptr,
            delta_ptr,
            blocks_ptr,
            T,
            stride_prefix_m,
            stride_delta_m,
            stride_block_m,
            pbuf,
            dbuf,
            bbuf,
            pid,
            0,
            HIDDEN,
            NUM_BLOCKS,
            HAS_DELTA,
            NBP,
            BD,
            PS,
            PW,
            smem_layout,
        )

    cols = gl.arange(0, C, layout=gl.SliceLayout(0, layout))[None, :]
    rows = gl.arange(0, NBP, layout=gl.SliceLayout(1, layout))[:, None]
    w = ()
    ow = ()
    for c in gl.static_range(NCH):
        cc = c * C + cols
        if NUM_BLOCKS > 0:
            wc = gl.load(norm_weight_ptr + cc, mask=cc < HIDDEN, other=0.0).to(
                gl.float32
            )
            if qk_weight_ptr is not None:
                wc = wc * gl.load(qk_weight_ptr + cc, mask=cc < HIDDEN, other=0.0).to(
                    gl.float32
                )
            w += (wc,)
        if APPLY_OUTPUT_NORM:
            wc_out = gl.load(output_norm_weight_ptr + cc, mask=cc < HIDDEN, other=0.0)
            ow += (wc_out if DENSE else wc_out.to(gl.float32),)

    if EARLY and not DENSE:
        _issue_plain(
            VALID,
            shards,
            n,
            senders,
            prefix_ptr,
            delta_ptr,
            blocks_ptr,
            T,
            stride_prefix_m,
            stride_delta_m,
            stride_block_m,
            pbuf,
            dbuf,
            bbuf,
            pid,
            0,
            HIDDEN,
            NUM_BLOCKS,
            HAS_DELTA,
            NBP,
            BD,
            PS,
            PW,
            smem_layout,
        )

    # Rotate the first destination across workgroups.
    peer_ptrs = ()
    for j in gl.static_range(4):
        peer = (pid + j + rank + 1) % 4
        p_dst = gl.load(dest_ptrs + peer).to(gl.pointer_type(dtype))
        peer_ptrs += (gl.multiple_of(p_dst, 16),)

    for k in range(n_tok):
        tok = pid + k * grid
        tok64 = tok if DENSE else tok.to(gl.int64)
        slot = k % NSLOT
        bank_slot = k % BANK_SLOTS
        if not EARLY and UB == 0:
            # All waves must finish the prior slot before TDM refills it.
            gl.barrier()
        if EARLY and not STAGE_BANK:
            gl.amd.gfx1250.tdm.async_wait(0)
        elif NSLOT == 1 and not STAGE_BANK:
            _issue_plain(
                VALID,
                shards,
                n,
                senders,
                prefix_ptr,
                delta_ptr,
                blocks_ptr,
                T,
                stride_prefix_m,
                stride_delta_m,
                stride_block_m,
                pbuf,
                dbuf,
                bbuf,
                tok,
                0,
                HIDDEN,
                NUM_BLOCKS,
                HAS_DELTA,
                NBP,
                BD,
                PS,
                PW,
                smem_layout,
            )
            gl.amd.gfx1250.tdm.async_wait(0)
        elif k + 1 < n_tok:
            _issue_plain(
                VALID,
                shards,
                n,
                senders,
                prefix_ptr,
                delta_ptr,
                blocks_ptr,
                T,
                stride_prefix_m,
                stride_delta_m,
                stride_block_m,
                pbuf,
                dbuf,
                bbuf,
                pid + (k + 1) * grid,
                (k + 1) % 2,
                HIDDEN,
                NUM_BLOCKS,
                HAS_DELTA,
                NBP,
                BD,
                PS,
                PW,
                smem_layout,
                LOAD_INPUT=not STAGE_BANK,
            )
            # The incoming bank lands in the alternate slot. Wait for this
            # row's inputs, leaving only the next bank outstanding.
            gl.amd.gfx1250.tdm.async_wait(len(PW) if STAGE_BANK else L)
        else:
            gl.amd.gfx1250.tdm.async_wait(0)
        if UB == 0 and EXPLICIT_READY:
            gl.barrier()

        # Form the rounded prefix and the RMS-normalized gating logits.
        p = ()
        dot_p = gl.zeros([1, C], gl.float32, layout)
        sq_p = gl.zeros([1, C], gl.float32, layout)
        dot_b = gl.zeros([NBP, C], gl.float32, layout)
        sq_b = gl.zeros([NBP, C], gl.float32, layout)
        for i in gl.static_range(len(PW)):
            for j in gl.static_range(min(PW[i], NCH * C - PS[i]) // C):
                cc = PS[i] + j * C + cols
                pc = pbuf.index(slot).slice(PS[i] + j * C, C, 1).load(layout)
                if HAS_DELTA:
                    dc = dbuf.index(slot).slice(PS[i] + j * C, C, 1).load(layout)
                    if RECEIVE:
                        # Producer sends three BF16 slots in ring order. The final local
                        # cut can be inside a row. Do each BF16 rounding before AttnRes.
                        offset = tok * HIDDEN + cc
                        b = (
                            senders[0]
                            .index(slot)
                            .slice(PS[i] + j * C, C, 1)
                            .load(layout)
                        )
                        z = (
                            senders[1]
                            .index(slot)
                            .slice(PS[i] + j * C, C, 1)
                            .load(layout)
                        )
                        u = (
                            senders[2]
                            .index(slot)
                            .slice(PS[i] + j * C, C, 1)
                            .load(layout)
                        )
                        y = _fold(dc, b, z, u)
                        if (tok + 1) * HIDDEN > cut:
                            y = gl.where(offset < cut, y, _fold(b, z, u, dc))
                        pc = _padd(pc, y)
                    else:
                        pc = (pc.to(gl.float32) + dc.to(gl.float32)).to(dtype)
                    if STORE_PREFIX and not (RECEIVE and NUM_BLOCKS <= 4):
                        gl.store(
                            prefix_ptr + tok64 * stride_prefix_m + cc,
                            pc,
                            mask=cc < HIDDEN,
                        )
                if WRITE_BLOCK:
                    gl.store(
                        blocks_ptr
                        + tok64 * stride_block_m
                        + BLOCK_WRITE_IDX * HIDDEN
                        + cc,
                        pc,
                        mask=cc < HIDDEN,
                    )
                p += (pc if DENSE else pc.to(gl.float32),)
                pc = pc.to(gl.float32)
                if NUM_BLOCKS > 0:
                    v = (
                        bbuf[i]
                        .index(bank_slot)
                        .slice(j * C, C, 1)
                        .load(layout)
                        .to(gl.float32)
                    )
                    dot_p = gl.fma(pc, w[PS[i] // C + j], dot_p)
                    sq_p = gl.fma(pc, pc, sq_p)
                    dot_b = gl.fma(v, w[PS[i] // C + j], dot_b)
                    sq_b = gl.fma(v, v, sq_b)

        if NUM_BLOCKS > 0:
            if NUM_BLOCKS == 1:
                # Match the one-block producer's joint reduction tree.
                sums = gl.sum(
                    gl.join(gl.join(dot_b, sq_b), gl.join(dot_p, sq_p)), axis=1
                )
                pair_b, pair_p = gl.split(sums)
                d_b, q_b = gl.split(pair_b)
                d_p, q_p = gl.split(pair_p)
                row_layout: gl.constexpr = gl.SliceLayout(1, layout)
                d_b = gl.convert_layout(d_b, row_layout)[:, None]
                q_b = gl.convert_layout(q_b, row_layout)[:, None]
                d_p = gl.convert_layout(d_p, row_layout)[:, None]
                q_p = gl.convert_layout(q_p, row_layout)[:, None]
                logit_p = d_p * gl.rsqrt(q_p * (1.0 / HIDDEN) + eps)
                logit_b = d_b * gl.rsqrt(q_b * (1.0 / HIDDEN) + eps)
            else:
                logit_p = gl.sum(dot_p, axis=1, keep_dims=True) * gl.rsqrt(
                    gl.sum(sq_p, axis=1, keep_dims=True) * (1.0 / HIDDEN) + eps
                )
                logit_b = gl.sum(dot_b, axis=1, keep_dims=True) * gl.rsqrt(
                    gl.sum(sq_b, axis=1, keep_dims=True) * (1.0 / HIDDEN) + eps
                )
            if NBP > NUM_BLOCKS:
                logit_b = gl.where(rows < NUM_BLOCKS, logit_b, float("-inf"))
            m = gl.maximum(gl.max(logit_b, axis=0, keep_dims=True), logit_p)
            e_p = gl.exp(logit_p - m)
            e_b = gl.exp(logit_b - m)
            rden = 1.0 / (gl.sum(e_b, axis=0, keep_dims=True) + e_p)
            e_p = e_p * rden
            e_b = e_b * rden

        # Mix the live residuals and compute the output RMS.
        mixed = ()
        sq_o = gl.zeros([1, C], gl.float32, layout)
        for i in gl.static_range(len(PW)):
            for j in gl.static_range(min(PW[i], NCH * C - PS[i]) // C):
                mc = p[PS[i] // C + j].to(gl.float32)
                if NUM_BLOCKS > 0:
                    v = (
                        bbuf[i]
                        .index(bank_slot)
                        .slice(j * C, C, 1)
                        .load(layout)
                        .to(gl.float32)
                    )
                    mc = mc * e_p
                    for r in gl.static_range(NUM_BLOCKS):
                        mc = gl.fma(
                            gl.amd.slice(v, [1, C], [r, 0]),
                            gl.amd.slice(e_b, [1, 1], [r, 0]),
                            mc,
                        )
                if APPLY_OUTPUT_NORM:
                    sq_o = gl.fma(mc, mc, sq_o)
                mixed += (mc,)

        if EARLY:
            if UB == 0:
                gl.barrier()
            if k + 1 < n_tok:
                _issue_plain(
                    VALID,
                    shards,
                    n,
                    senders,
                    prefix_ptr,
                    delta_ptr,
                    blocks_ptr,
                    T,
                    stride_prefix_m,
                    stride_delta_m,
                    stride_block_m,
                    pbuf,
                    dbuf,
                    bbuf,
                    pid + (k + 1) * grid,
                    0,
                    HIDDEN,
                    NUM_BLOCKS,
                    HAS_DELTA,
                    NBP,
                    BD,
                    PS,
                    PW,
                    smem_layout,
                    LOAD_BANK=not STAGE_BANK,
                )

        # Avoid a store wait at the input-slot handoff on shallow layers.
        if RECEIVE and NUM_BLOCKS <= 4 and STORE_PREFIX:
            for c in gl.static_range(NCH):
                gl.store(
                    prefix_ptr + tok64 * stride_prefix_m + c * C + cols, p[c].to(dtype)
                )

        if APPLY_OUTPUT_NORM:
            rstd = gl.rsqrt(
                gl.sum(sq_o, axis=1, keep_dims=True) * (1.0 / HIDDEN) + output_norm_eps
            )

        out_bf16 = ()
        for c in gl.static_range(NCH):
            oc = mixed[c]
            if APPLY_OUTPUT_NORM:
                oc = oc * rstd * ow[c].to(gl.float32)
            out_bf16 += (oc.to(dtype),)

        # All seven chunks are complete, including in a padded token row.
        row_off = (rank * T + tok).to(gl.int64) * HIDDEN
        # Interleave peer writes to spread each burst across destinations.
        if RECEIVE:
            for j in gl.static_range(4):
                for c in gl.static_range(NCH):
                    gl.store(
                        peer_ptrs[(j + c) % 4] + row_off + c * C + cols, out_bf16[c]
                    )
        else:
            for j in gl.static_range(4):
                dst_row = peer_ptrs[j] + row_off
                for c in gl.static_range(NCH):
                    cc = c * C + cols
                    gl.store(dst_row + cc, out_bf16[c])
