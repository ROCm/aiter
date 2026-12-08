# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1 attention KV seam for gfx1250: query RoPE in place, and the
KV row's RoPE -> BF16 -> MXFP8 round trip into its sinks, in one launch.

The semantics are those of ATOM's ``_rope_window_kernel``
(``atom/model_ops/deepseek_v41/rope_window.py``) for a BF16 query rotated in
place; see ``aiter/ops/flydsl/rope_quant_window.py`` for the API.

One block per token. Its first ``q_threads`` lanes rotate the token's query
tails (``heads x rope`` BF16, 16 B a lane per step) and the last ``D /
kv_elems`` lanes run the KV row, ``kv_elems`` (8 or 16) elements a lane, the
lanes of a 32-wide MXFP8 group reducing its amax by shuffles.
RoPE pairs are GPT-J (interleaved) pairs, the table indexed
``position * rope / 2 + pair``.

The KV chain is ATOM's arithmetic op for op so the bytes match: every pair
rotates in fp32 (a NoPE pair by cos 1, sin 0, which is what decides the sign
of a zero), the row rounds to BF16, the group amax is floored at 1e-10 and
scaled by ``fp32(1 / 448)``, the E8M0 code rounds up (``exponent + (mantissa
!= 0)``), values multiply by the exact power-of-two reciprocal, clamp to
+-448 and convert to E4M3 nearest-even, and the dequantized row is the E4M3
value times the scale.

Addresses are 64-bit kernel arguments turned into buffer resources (the
``rmsnorm_gfx1250`` pattern): a ring row's byte offset passes 2^31 in a large
pool, and every per-token base here is block-uniform. The table and
metadata reads are bounded by their tensors' sizes, so a padding row's ``-1``
position reads a zero cos/sin rather than memory before the table.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.arith import maxnumf, minnumf
from flydsl.expr.typing import Int32, Int64, T

from .mega_moe_tp.common import bld, bst, rsrc

WAVE = 32
VEC = 8  # BF16 elements per 16 B access
MX_GROUP = 32
FP8_MAX = 448.0
AMAX_FLOOR = 1e-10


def _pack_bf16(vals):
    """f32 values as BF16 (nearest-even), packed into i32 words."""
    return fx.Vector.from_elements(vals, fx.Float32).to(fx.BFloat16).bitcast(fx.Int32)


def _rotate(x, cos, sin):
    """GPT-J rotation of ``x``'s pairs ``(x[2i], x[2i+1])`` by ``(cos[i],
    sin[i])`` in fp32, unfused like the reference: even*c - odd*s, even*s +
    odd*c."""
    out = []
    for i in range_constexpr(len(cos)):
        even, odd = x[2 * i], x[2 * i + 1]
        out.append(even * cos[i] - odd * sin[i])
        out.append(even * sin[i] + odd * cos[i])
    return out


# Triton's tl.maximum / tl.minimum (and tl.max) on floats are maxnum / minnum:
# a NaN operand yields the other one. fx.max / fx.min propagate NaN.
def _fmax(a, b):
    return fx.Float32(maxnumf(a, b))


def _fmin(a, b):
    return fx.Float32(minnumf(a, b))


def _low_word(rs, index, elem_bytes, scalar=False):
    """Element ``index`` of an int32 or int64 table as i32 (the low word: an
    int64 -1 reads as -1). ``scalar``: ``index`` is wave-uniform and the load
    goes through SMEM, bounded by the resource like a vector one."""
    if not scalar:
        return fx.Int32(bld(rs, index * fx.Int32(elem_bytes), 0, T.i32))
    i32 = ir.IntegerType.get_signless(32)
    rsrc_v4 = llvm.bitcast(
        ir.VectorType.get([4], i32),
        llvm.ptrtoint(ir.IntegerType.get_signless(128), rs),
    )
    word = llvm.call_intrinsic(
        i32,
        "llvm.amdgcn.s.buffer.load.i32",
        [rsrc_v4, (index * fx.Int32(elem_bytes)).ir_value(), fx.Int32(0).ir_value()],
        [],
        [],
    )
    return fx.Int32(word)


# FlyDSL has no typed f32 <-> E4M3 vector conversion. gfx1250 has
# v_cvt_pk_fp8_f32 (nearest-even, the encode); its decode is done in integer
# arithmetic, which is exact: E4M3 widens to f32 without rounding.
def _fp8x4(v):
    lo = rocdl.cvt_pk_fp8_f32(
        res=T.i32, src_a=v[0], src_b=v[1], old=fx.Int32(0), word_sel=False
    )
    return fx.Int32(
        rocdl.cvt_pk_fp8_f32(res=T.i32, src_a=v[2], src_b=v[3], old=lo, word_sel=True)
    )


def _e4m3_to_f32(byte):
    """An E4M3 (OCP, fn) byte as f32. A subnormal (exponent 0, zero included)
    is ``mantissa * 2^-9``; NaN cannot occur, the encode saturates at 448."""
    sign = (byte & 0x80) << 24
    exponent = (byte >> 3) & 0xF
    mantissa = byte & 0x7
    normal = sign | ((exponent + 120) << 23) | (mantissa << 20)
    tiny = (mantissa.to(fx.Float32) * fx.Float32(2.0**-9)).bitcast(fx.Int32) | sign
    return (exponent == fx.Int32(0)).select(tiny, normal).bitcast(fx.Float32)


def _dequant_fp8x4(word, scale):
    """Four E4M3 bytes of ``word`` (low byte first) times the power-of-two
    ``scale``: ``fp8.to(f32) * step`` as the reference computes it."""
    return [_e4m3_to_f32((word >> (8 * k)) & 0xFF) * scale for k in range(4)]


@functools.cache
def build_rope_quant_window(
    heads: int,
    dim: int,
    rope: int,
    *,
    has_query: bool,
    emit_qat: bool,
    emit_packed: bool,
    ring: str,  # "" | "bf16" | "planar"
    ring_slots: int = 1,
    slot_rows: int = 0,
    ring_stride: int = 1,
    run_rows: int = 0,
    pos_bytes: int = 4,
    meta_bytes: int = 4,
    q_threads: int = 128,
    kv_elems: int = 8,
):
    """Build the launcher. ``ring_*`` are the window's ``WindowParams`` (the
    row of position ``p`` in slot ``s`` is ``s * slot_rows + ring_start +
    (p % ring_slots) // ring_stride * run_rows + (p % ring_slots) %
    ring_stride``). ``pos_bytes`` / ``meta_bytes``: element size of
    ``positions`` and of ``batch_ids`` / ``cu_seqlens_q`` / ``slots``.
    ``q_threads``: lanes rotating the query tails; ``kv_elems``: KV elements a
    lane (8 or 16, i.e. 64 or 32 KV lanes for a 512-wide row)."""
    has_kv = emit_qat or emit_packed or bool(ring)
    if not (has_query or has_kv):
        raise ValueError("nothing to do: no query and no KV sink")
    if dim % 256 or rope % 16 or not 0 < rope <= dim:
        raise ValueError(f"unsupported dim={dim} rope={rope}")
    half = rope // 2
    tail_vecs = rope // VEC  # 16 B vectors in one query head's RoPE tail
    q_vecs = heads * tail_vecs
    if has_query:
        if q_threads % WAVE or q_threads % tail_vecs:
            raise ValueError(f"q_threads={q_threads} must divide into waves and tails")
        q_steps = (q_vecs + q_threads - 1) // q_threads
    else:
        q_threads = 0
    if kv_elems not in (8, 16):
        raise ValueError(f"kv_elems={kv_elems} must be 8 or 16")
    kv_threads = dim // kv_elems if has_kv else 0
    threads = q_threads + kv_threads
    kv_vecs = kv_elems // VEC  # 16 B accesses a KV lane
    nope_lanes = (dim - rope) // kv_elems  # rope % 16 == 0: whole lanes
    groups = dim // MX_GROUP
    lanes_per_group = MX_GROUP // kv_elems
    q_row_bytes = heads * dim * 2
    table_row_bytes = half * 2

    def query_part(tid, token, position, query_addr, cos_rs, sin_rs):
        q_rs = rsrc(query_addr + fx.Int64(token) * fx.Int64(q_row_bytes), q_row_bytes)
        sub = tid % fx.Int32(tail_vecs)  # same tail vector on every step
        table = position * fx.Int32(table_row_bytes) + sub * fx.Int32(VEC)
        cos = _bf16s(bld(cos_rs, table, 0, T.vec(2, T.i32)), VEC // 2)
        sin = _bf16s(bld(sin_rs, table, 0, T.vec(2, T.i32)), VEC // 2)
        offsets, loads = [], []
        for step in range_constexpr(q_steps):
            vec = tid + fx.Int32(step * q_threads)
            head = vec // fx.Int32(tail_vecs)
            # Past the last head (q_vecs % q_threads != 0) the offset is past
            # the resource and the load / store are dropped.
            off = head * fx.Int32(dim * 2) + fx.Int32((dim - rope) * 2) + sub * 16
            offsets.append(off)
            loads.append(bld(q_rs, off, 0, T.vec(4, T.i32)))
        for step in range_constexpr(q_steps):
            out = _rotate(_bf16s(loads[step], VEC), cos, sin)
            bst(_pack_bf16(out), q_rs, offsets[step], 0)

    def kv_part(
        lane,
        token,
        position,
        kv_addr,
        kv_stride,
        cos_rs,
        sin_rs,
        qat_addr,
        values_addr,
        values_stride,
        scales_addr,
        scales_stride,
        pool_addr,
        pool_scale_addr,
        batches_addr,
        cu_addr,
        slots_addr,
        ring_start,
        meta_sizes,
    ):
        tok64 = fx.Int64(token)
        kv_rs = rsrc(kv_addr + tok64 * fx.Int64(kv_stride) * fx.Int64(2), dim * 2)
        row_off = lane * fx.Int32(kv_elems * 2)  # this lane's bytes of a BF16 row
        x = []
        for v in range_constexpr(kv_vecs):
            x += _bf16s(bld(kv_rs, row_off + v * 16, 0, T.vec(4, T.i32)), VEC)
        # A NoPE lane takes cos 1, sin 0 like the reference rather than a copy:
        # x - y * 0 can turn a -0.0 into +0.0, and the E4M3 bytes keep it.
        rope_lane = lane >= fx.Int32(nope_lanes)
        pair = (lane - fx.Int32(nope_lanes)) * fx.Int32(kv_elems // 2)
        table = rope_lane.select(pair, fx.Int32(0)) * fx.Int32(2)
        table = table + position * fx.Int32(table_row_bytes)
        tvec = T.vec(kv_elems // 4, T.i32)  # kv_elems / 2 BF16 entries
        cos = _bf16s(bld(cos_rs, table, 0, tvec), kv_elems // 2)
        sin = _bf16s(bld(sin_rs, table, 0, tvec), kv_elems // 2)
        one, zero = fx.Float32(1.0), fx.Float32(0.0)
        cos = [rope_lane.select(c, one) for c in cos]
        sin = [rope_lane.select(s, zero) for s in sin]
        # Back through BF16 first: the amax sees the rounded row.
        y = _rotate(x, cos, sin)
        y = fx.Vector.from_elements(y, fx.Float32).to(fx.BFloat16).to(fx.Float32)
        y = [fx.Float32(y[i]) for i in range_constexpr(kv_elems)]

        amax = fx.absf(y[0])
        for v in y[1:]:
            amax = _fmax(amax, fx.absf(v))
        k = 1
        while k < lanes_per_group:  # the lanes of a 32-wide group
            amax = _fmax(amax, amax.shuffle_xor(k, WAVE))
            k *= 2
        amax = _fmax(amax, fx.Float32(AMAX_FLOOR))
        bits = (amax * fx.Float32(1.0 / FP8_MAX)).bitcast(fx.Int32)
        code = (bits >> 23) + ((bits & 0x7FFFFF) != 0).select(1, 0)
        recip = (fx.max(fx.Int32(254) - code, fx.Int32(0)) << 23).bitcast(fx.Float32)
        step = (code << 23).bitcast(fx.Float32)
        q = [
            _fmin(_fmax(v * recip, fx.Float32(-FP8_MAX)), fx.Float32(FP8_MAX))
            for v in y
        ]
        words = [_fp8x4(q[i : i + 4]) for i in range(0, kv_elems, 4)]
        fp8 = fx.Vector.from_elements(words, fx.Int32)
        fp8_off = lane * fx.Int32(kv_elems)  # this lane's bytes of an FP8 row
        # One lane a group stores its code; the others aim past the
        # resource (``groups`` bytes) and their stores are dropped. A select,
        # not an ``if``: this helper is not rewritten by the kernel's AST pass.
        lead = lane % fx.Int32(lanes_per_group) == fx.Int32(0)
        code_off = lead.select(lane // fx.Int32(lanes_per_group), fx.Int32(groups))

        need_bf16 = emit_qat or ring == "bf16"
        if const_expr(need_bf16):
            deq = [
                _pack_bf16(
                    _dequant_fp8x4(words[2 * v], step)
                    + _dequant_fp8x4(words[2 * v + 1], step)
                )
                for v in range(kv_vecs)
            ]

        def store_bf16(rs):
            for v in range_constexpr(kv_vecs):
                bst(deq[v], rs, row_off + v * 16, 0)

        if const_expr(emit_qat):
            qat_rs = rsrc(qat_addr + tok64 * fx.Int64(dim * 2), dim * 2)
            store_bf16(qat_rs)
        if const_expr(emit_packed):
            v_rs = rsrc(values_addr + tok64 * fx.Int64(values_stride), dim)
            bst(fp8, v_rs, fp8_off, 0)
            s_rs = rsrc(scales_addr + tok64 * fx.Int64(scales_stride), groups)
            bst(code.to(fx.Int8), s_rs, code_off, 0)
        if const_expr(ring):
            # Bounded by the tensors' sizes: a padding row's reads (batch 0,
            # which a step with no request does not have) come back 0.
            batches_n, cu_n, slots_n = meta_sizes
            batch = _low_word(rsrc(batches_addr, batches_n), token, meta_bytes)
            live = batch >= fx.Int32(0)
            safe_batch = live.select(batch, fx.Int32(0))
            end = _low_word(rsrc(cu_addr, cu_n), safe_batch + 1, meta_bytes)
            # Only a request's last ring_slots rows land: two rows of one
            # request never share a ring row.
            live = live & (token >= end - fx.Int32(ring_slots))
            slot = _low_word(rsrc(slots_addr, slots_n), safe_batch, meta_bytes)
            ring_pos = position % fx.Int32(ring_slots)
            row = (
                fx.Int64(slot) * fx.Int64(slot_rows)
                + ring_start
                + fx.Int64(
                    ring_pos // fx.Int32(ring_stride) * fx.Int32(run_rows)
                    + ring_pos % fx.Int32(ring_stride)
                )
            )
            # A dead row's resource is empty, so its stores are dropped.
            if const_expr(ring == "bf16"):
                nbytes = live.select(fx.Int32(dim * 2), fx.Int32(0))
                p_rs = rsrc(pool_addr + row * fx.Int64(dim * 2), nbytes)
                store_bf16(p_rs)
            else:
                nbytes = live.select(fx.Int32(dim), fx.Int32(0))
                p_rs = rsrc(pool_addr + row * fx.Int64(dim), nbytes)
                bst(fp8, p_rs, fp8_off, 0)
                nscale = live.select(fx.Int32(groups), fx.Int32(0))
                s_rs = rsrc(pool_scale_addr + row * fx.Int64(groups), nscale)
                bst(code.to(fx.Int8), s_rs, code_off, 0)

    @flyc.kernel(
        name=(
            f"rope_quant_window_h{heads}_d{dim}_r{rope}"
            f"{'_q' if has_query else ''}{'_qat' if emit_qat else ''}"
            f"{'_packed' if emit_packed else ''}{'_ring' + ring if ring else ''}"
            f"_kv{kv_elems}_gfx1250"
        ),
        known_block_size=[threads, 1, 1],
    )
    def kernel(
        query_addr: Int64,
        kv_addr: Int64,
        cos_addr: Int64,
        sin_addr: Int64,
        positions_addr: Int64,
        qat_addr: Int64,
        values_addr: Int64,
        scales_addr: Int64,
        pool_addr: Int64,
        pool_scale_addr: Int64,
        batches_addr: Int64,
        cu_addr: Int64,
        slots_addr: Int64,
        ring_start: Int64,
        kv_stride: Int32,
        values_stride: Int32,
        scales_stride: Int32,
        table_bytes: Int32,
        positions_size: Int32,
        batches_bytes: Int32,
        cu_bytes: Int32,
        slots_bytes: Int32,
    ):
        tid = fx.Int32(gpu.thread_id("x"))
        token = fx.Int32(gpu.block_id("x"))
        position = _low_word(
            rsrc(positions_addr, positions_size), token, pos_bytes, scalar=True
        )
        cos_rs = rsrc(cos_addr, table_bytes)
        sin_rs = rsrc(sin_addr, table_bytes)
        if const_expr(has_query and has_kv):
            if tid < fx.Int32(q_threads):
                query_part(tid, token, position, query_addr, cos_rs, sin_rs)
            else:
                kv_part(
                    tid - fx.Int32(q_threads),
                    token,
                    position,
                    kv_addr,
                    kv_stride,
                    cos_rs,
                    sin_rs,
                    qat_addr,
                    values_addr,
                    values_stride,
                    scales_addr,
                    scales_stride,
                    pool_addr,
                    pool_scale_addr,
                    batches_addr,
                    cu_addr,
                    slots_addr,
                    ring_start,
                    (batches_bytes, cu_bytes, slots_bytes),
                )
        elif const_expr(has_query):
            query_part(tid, token, position, query_addr, cos_rs, sin_rs)
        else:
            kv_part(
                tid,
                token,
                position,
                kv_addr,
                kv_stride,
                cos_rs,
                sin_rs,
                qat_addr,
                values_addr,
                values_stride,
                scales_addr,
                scales_stride,
                pool_addr,
                pool_scale_addr,
                batches_addr,
                cu_addr,
                slots_addr,
                ring_start,
                (batches_bytes, cu_bytes, slots_bytes),
            )

    @flyc.jit
    def launch(
        query_addr: Int64,
        kv_addr: Int64,
        cos_addr: Int64,
        sin_addr: Int64,
        positions_addr: Int64,
        qat_addr: Int64,
        values_addr: Int64,
        scales_addr: Int64,
        pool_addr: Int64,
        pool_scale_addr: Int64,
        batches_addr: Int64,
        cu_addr: Int64,
        slots_addr: Int64,
        ring_start: Int64,
        kv_stride: Int32,
        values_stride: Int32,
        scales_stride: Int32,
        table_bytes: Int32,
        positions_size: Int32,
        batches_bytes: Int32,
        cu_bytes: Int32,
        slots_bytes: Int32,
        tokens: Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(
            query_addr,
            kv_addr,
            cos_addr,
            sin_addr,
            positions_addr,
            qat_addr,
            values_addr,
            scales_addr,
            pool_addr,
            pool_scale_addr,
            batches_addr,
            cu_addr,
            slots_addr,
            ring_start,
            kv_stride,
            values_stride,
            scales_stride,
            table_bytes,
            positions_size,
            batches_bytes,
            cu_bytes,
            slots_bytes,
        ).launch(grid=(fx.Int64(tokens), 1, 1), block=(threads, 1, 1), stream=stream)

    return launch


def _bf16s(raw, n):
    """A load of ``n`` BF16 as a list of ``n`` f32."""
    v = fx.Vector(raw).bitcast(fx.BFloat16).to(fx.Float32)
    return [fx.Float32(v[i]) for i in range_constexpr(n)]
